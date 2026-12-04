"""Stable causal FIR followed by a compact neural residual (48 kHz prototype)."""
import numpy as np
from scipy.linalg import toeplitz, solve
from scipy.signal import correlate, lfilter
from numpy.lib.stride_tricks import sliding_window_view
import torch
from torch import nn


def fit_fir(x,y,taps=129,ridge=1e-6):
    """Exact finite-window causal least squares with ridge regularization.

    Correlations describe full linear convolution. Remove the unobserved
    tail from the Gram matrix; this avoids materializing a huge design matrix.
    """
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if (x.ndim!=1 or x.shape!=y.shape or type(taps) is not int or
            not 2<=taps<=257 or len(x)<4*taps or not 0<ridge<=.1
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('Invalid FIR calibration.')
    n=len(x)
    xx=correlate(x,x,mode='full',method='fft')[n-1:n-1+taps]
    xy=correlate(y,x,mode='full',method='fft')[n-1:n-1+taps]
    gram=toeplitz(xx)
    tail=sliding_window_view(np.pad(x[-(taps-1):],(0,taps-1)),taps)[:,::-1]
    gram-=tail.T@tail
    if xx[0]/n<1e-10:raise ValueError('Calibration excitation is silent.')
    gram.flat[::taps+1]+=ridge*xx[0]
    h=solve(gram,xy,assume_a='pos')
    if not np.isfinite(h).all() or np.sum(np.abs(h))>32:
        raise ValueError('Unbounded or invalid FIR; check calibration level/alignment.')
    return h.astype(np.float32)


def filter_audio(x,h):
    return lfilter(np.asarray(h,dtype=np.float64),[1.],x).astype(np.float32)


class HybridResidual(nn.Module):
    """Inputs are nine samples of the FIR output; output is DSP + residual."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(9,32),nn.Tanh(),nn.Linear(32,1))
        # Start at the measured DSP baseline.
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self,x):
        windows=x.unfold(-1,9,1)
        correction=self.net(windows).squeeze(-1)
        # Subtract DC prediction for an all-zero window; silence stays silent.
        zero=self.net(torch.zeros(1,9,device=x.device,dtype=x.dtype)).reshape(())
        return windows[...,-1]+correction-zero
