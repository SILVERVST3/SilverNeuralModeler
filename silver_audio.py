"""Streaming mono paired WAV audio and integer delay alignment."""
from pathlib import Path
import hashlib
import numpy as np
import soundfile as sf
from scipy.signal import correlate


def fingerprint(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def estimate_delay(x, y, max_delay):
    """Positive delay means target lags input. Fixed interior overlap for every lag."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n = min(len(x), len(y))
    d = int(max_delay)
    if d < 0 or n <= 2*d + 1024:
        raise ValueError('Insufficient alignment audio; reduce --max-delay or specify --delay.')
    ref = x[d:n-d].copy()
    ref -= ref.mean()
    z = y[:n]
    m = len(ref)
    sums = np.r_[0., np.cumsum(z)]
    squares = np.r_[0., np.cumsum(z*z)]
    var = np.maximum(squares[m:]-squares[:-m]-(sums[m:]-sums[:-m])**2/m, 0)
    norm = np.linalg.norm(ref)*np.sqrt(var)
    if np.linalg.norm(ref) < 1e-6:
        raise ValueError('Silent input: cannot align.')
    scores = np.divide(correlate(z, ref, mode='valid', method='fft'), norm,
                       out=np.zeros_like(norm), where=norm > 1e-10)
    k = int(np.argmax(np.abs(scores)))
    peak = float(abs(scores[k]))
    alternatives = np.abs(scores).copy()
    alternatives[max(0,k-2):k+3] = 0
    second = float(alternatives.max(initial=0))
    if peak < .3 or (second > .97*peak and second > .3):
        raise ValueError(f'Ambiguous alignment: peak={peak:.3f}, alternative={second:.3f}; use --delay with verified samples.')
    return k-d, float(scores[k])


class Pair:
    def __init__(self, dry, wet, delay=None, max_delay=4800, sample_rate=48000):
        if sample_rate not in (48000, 96000, 192000):
            raise ValueError('Unsupported training sample rate.')
        self.sample_rate = sample_rate
        self.x = sf.SoundFile(str(dry))
        try:
            self.y = sf.SoundFile(str(wet))
            for f in (self.x, self.y):
                if f.format not in ('WAV', 'WAVEX', 'RF64') or f.channels != 1 or f.samplerate != sample_rate:
                    raise ValueError(f'Both files must be mono WAV at {sample_rate} Hz; no independent normalization.')
            if delay is None:
                n = min(len(self.x), len(self.y), 20*sample_rate)
                self.delay, self.correlation = estimate_delay(self.x.read(n, dtype='float32'),
                                                               self.y.read(n, dtype='float32'), max_delay)
            else:
                self.delay, self.correlation = int(delay), None
            self.x0, self.y0 = max(0,-self.delay), max(0,self.delay)
            self.frames = min(len(self.x)-self.x0, len(self.y)-self.y0)
            if self.frames < sample_rate//10:
                raise ValueError('Aligned overlap must exceed 0.1 second.')
        except Exception:
            self.close()
            raise

    def close(self):
        self.x.close()
        if hasattr(self, 'y'):
            self.y.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def read(self, start, length, context=8):
        """Read target region and preceding input samples, zero-padding only at overlap start."""
        if start < 0 or length < 1 or start+length > self.frames:
            raise ValueError('Block outside aligned audio.')
        available = min(start, context)
        self.x.seek(self.x0+start-available)
        x = self.x.read(length+available, dtype='float32')
        self.y.seek(self.y0+start)
        y = self.y.read(length, dtype='float32')
        if len(x) != length+available or len(y) != length or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Short read or nonfinite WAV samples.')
        return np.pad(x, (context-available,0)), y
