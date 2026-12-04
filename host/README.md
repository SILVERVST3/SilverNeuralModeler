# Silver Plugin Modeler — host bootstrap 0.1.0

Base: Silver Neural Suite 1.0.1-preview, pinned validated source cb8d44a93edce60d131814595bfbe6e594a402e5; main consolidation c4835f46e6ce836ec9f5ebee197d13be7493f00c. Reuse Capture Lab and neural training/export, no copy of external plug-in binaries. Development temporarily in this branch because the separate SilverPluginModeler repository was not found and the connector cannot create repositories. Transfer this branch or selected host files when a repository is available.

## Build
Windows x64, Visual Studio 2022, CMake, Git; JUCE 8.0.6.
```bat
cmake -S host -B build-host -A x64
cmake --build build-host --config Release
```
Or combined build `cmake -S player -B build-host -A x64 -DSILVER_BUILD_CAPTURE_HOST=ON`. Host EXE is under SilverPluginHost_artefacts/Release. CI builds it and tests the native Player at unity (no model); this is a host plumbing test, not a fidelity test.

## Use on authorized effects only
Source environment with requirements-audio.txt. Scan does not load plug-ins.
```bat
python host_capture.py scan
SilverPluginHost.exe inspect "C:\Program Files\Common Files\VST3\Silver Neural Player.vst3" classes.json
SilverPluginHost.exe parameters "C:\Program Files\Common Files\VST3\Silver Neural Player.vst3" parameters.json 0
python host_capture.py capture "path\SilverPluginHost.exe" "C:\Program Files\Common Files\VST3\Silver Neural Player.vst3" captures\test1 --class-index 0 --seconds 60 --authorized
```
Optional repeatable --param INDEX=VALUE, normalized 0–1; use the parameter report from the same version/class. Capture runs separate processes for inspection, training and measurement render; each has a timeout. It creates raw WAVs, JSON reports, logs, capture_manifest.json and capture_run.json. For training use the Suite with training.wav and training_wet.wav, verify alignment first and use declared latency if appropriate. Measurement uses declared integer latency, no automatic alignment verification. Training and measurements are separate signals. No state/preset copying, binary extraction, activation bypass or network upload. Capture only software you are authorized to analyze.

## Limits
CLI native host plus Python orchestrator, not the final GUI/installer. Windows x64 offline only, 48 kHz, fixed 256 frames, main mono/stereo input/output, automated Capture Lab mono only; 1-second appended tail and constant declared latency <=48000. No MIDI, sidechain, transport, sample-accurate automation, vendor-specific editors, preset import, dynamic latency or crash-resilient persistent catalog. One worker per command isolates host crashes from Python controller, but not a security sandbox; unknown native code can access the user's files and processes. Timeout terminates the direct child, not a process tree. No guarantee of support for arbitrary plug-ins. The host records current normalized parameters, class and output metadata. Automated classification, multi-parameter sweep, neural training orchestration and independent project generation are next steps, not implemented here. The original plug-in is needed only for capture; existing Suite can export .snm for its Player. No release or licensed distribution implied.

## Host Lab 0.2 — GUI
Open Silver Neural Modeler from this branch (source installation or preview package once validated), then VST3 HOST LAB. Download the native host artifact separately and select SilverPluginHost.exe. Scan lists paths without loading them; choose a trusted VST3, confirm authorization, identify a class, read parameters, and mark the settings you want to override. The normalized values are 0–1, not necessarily physical units. Choose a new output folder and capture duration. Capture runs in a supervised subprocess and plots the 27 measurement rows; log and raw files remain on disk. The host EXE is not yet bundled into the Suite installer. No auto-training or project generator in this stage. Capture workers have bounded per-command timeouts but no cancellation UI; the dialog stays open until the operation ends.

## Host Lab 0.3 — Auto Analyzer
Enable Auto Analyzer in the GUI (default) or add --analyze to the capture command. The supervisor renders seven additional mono 48 kHz probes at the same selected parameter positions, each in a fresh native instance. It subtracts the silence baseline for additivity and homogeneity measurements, checks repeatability, and compares the response to identical low-level tones before and after a loud tone. It combines this evidence with the 27 existing frequency/level measurements. All raw WAVs, hashes and host logs are retained in analysis/. The analyzer_report.json contains metrics, heuristic thresholds, classification and candidate DSP architectures.

Labels: linear_flat, linear_colored, nonlinear, nonlinear_colored, dynamic_or_memory, inconclusive. These are behavioral observations for one setting, not identification of internal algorithms. Noise, nondeterminism or inadequate signal may make the result inconclusive; time-dependent filters and modulation may resemble compression. No impulse/phase fit, IMD/aliasing quantification, automatic FIR/IIR design, parameter sweep or model training yet. Use independent validation recordings to compare suggested models. CI exercises a real unity VST3 and synthetic filter/saturation/dynamic fixtures. Seven extra worker calls add capture time and disk usage. The actual original VST3 is required for measurement but is not redistributed.

## Host Lab 0.4 — Adaptive Capture
After reading plugin parameters, select an automatable continuous control (for example Drive) in the sweep combo, leave its fixed-setting checkbox unchecked, and click CAPTURA PARAMÉTRICA. Select a new folder. Other continuous automatable parameters are explicitly pinned to their initial or selected values (max 256); other reported automatable settings are checked for consistency across renders. The host checks the selected parameter's actual reported position, not just the requested value. A plugin that quantizes or changes a setting beyond tolerance may be rejected.

Initial training positions: 0%, 25%, 50%, 75%, 100%. The optional midpoint probes at 12.5% and 62.5% compare the aligned waveform with the arithmetic average of adjacent responses using the same dry signal. Keep up to two extra training positions if the relative RMS interpolation error is at least 3% (CLI threshold and max-extra adjustable). This is a limited one-dimensional refinement, not exhaustive optimization. Reserved 37.5% and 87.5% validation captures use a separately seeded dry recording and are never used for training or refinement. Captures preserve the raw 48 kHz float WAV, plugin-declared latency and host reports. Low marker correlation is flagged and requires manual verification; it does not prove the actual delay. No automatic loudness normalization.

```bat
python host_capture.py sweep "path\SilverPluginHost.exe" "path\authorized.vst3" captures\drive_sweep --control 2 --seconds 30 --authorized
```
Replace 2 with the index reported for your chosen continuous parameter. Repeat --param INDEX=VALUE for fixed overrides, excluding the swept parameter. The GUI uses default refinement. The output captures.json is compatible with Capture Lab > Treinar Drive paramétrico. Use it after reviewing sweep_report.json and verifying alignment. The current Drive MLP has only short memory, and the resulting Player knob is still called Neural Drive even if the original control has another name. No automatic training, parameter-label export or plugin project generation yet. Multiple controls, discrete settings and time-varying automation are not modeled. Separate validation is used for model selection; reserve another independent test for final fidelity.

The CI adds a synthetic nonlinear delayed worker fixture and a sweep through the native unity VST3. These test workflow and refinement behavior, not reproduction of a commercial plugin.

## Host Lab 0.5 — Auto Trainer
Choose AUTO TRAINER, select a completed capture folder (fixed capture_run.json or parametric captures.json), confirm authorization and manually verified alignment/settings. Choose 1–200 epochs per candidate (default 20). Runs use CPU, 6 threads by default; the CLI exposes bounded steps, batch, length, threads, learning rate and seed. New output directory, no overwrite of captures or previous runs. Fixed settings: MLP/TCN for linear/nonlinear/unknown classification (provisional neural baseline, no conventional filter fit yet); LSTM8/GRU8 for dynamic_or_memory. Inconclusive analyzer results stop training. Both candidates are scored on the same separate measurement WAV, with declared latency removed from the target; recurrent checkpoints also use that measurement for epoch selection. Parametric capture currently supports Drive MLP only; validation at held-out positions uses independent WAVs and explicitly recorded nonnegative delays. No architecture search beyond these candidates.
 
Outputs: candidate checkpoints and training reports; fixed-capture frequency and harmonic comparison reports and aligned reference/model WAVs; parametric validation WAVs for listening; auto_train_report.json with scores and selected model. Selection minimizes raw ESR (no gain compensation); the default quality gate is ESR <=0.01 (SNR >=20 dB), at every held-out position for parametric models. This is a configurable engineering target, not proof of fidelity. Export is model.snm if the target is met, candidate_unvalidated.snm otherwise. Use the latter only for exploratory testing at low monitor volume. A separate blind test is needed before any claim of faithful reproduction. No automatic FIR/IIR synthesis, live automation, multi-control training or self-contained generated plug-in yet. GUI has no pause/cancel for this operation; use bounded epochs. Original VST3 is not needed for training existing captures. 
```bat
python auto_train.py captures\drive_sweep runs\auto_01 --epochs 20 --alignment-confirmed
```
CI includes synthetic fixed and parametric end-to-end training tests and a frozen EXE worker smoke test. The native host is still a separate download.

## Host Lab 0.6 — Auto Refinement
The AUTO TRAINER action now runs up to three refinement cycles. Choose initial epochs and maximum cycles. Each cycle trains fresh candidates on the same capture; the learning rate is halved, seed incremented and epoch budget increased to 2x/3x (capped at 200). With default 20 initial epochs the budgets are 20, 40, 60 per candidate, if all cycles are needed. This is bounded retraining, not continued optimizer state or automatic capture expansion. Stop as soon as the ESR engineering target is met, after two consecutive cycles with less than 2% relative improvement in the best worst-case ESR, or at the cycle limit. Preserve the best worst-case validation ESR, using mean ESR as a tiebreaker. No normalization of original or generated audio.

Each round retains the original Auto Trainer reports, checkpoints, measurement comparisons and WAVs. The spectral_report.json records raw ESR/SNR, RMS and seven bands of power-spectrum differences from 20 Hz to 20 kHz for the selected candidate. The top-level refinement_report.json records all cycle settings, scores, stop reason, selected checkpoint and SHA-256 hashes of input files and exported model. Source capture fingerprint changes abort refinement; output directories must be new. Final output is model.snm only if the configured ESR target is reached, otherwise candidate_unvalidated.snm. Reusing selection validation over rounds can overfit; a genuinely independent final test is still required. Spectral analysis is diagnostic only, not automatic EQ or an additional acceptance gate.

```bat
python auto_refine.py captures\drive_sweep runs\refinement_01 --epochs 20 --rounds 3 --alignment-confirmed
```
Tests cover a worse later round, stop conditions, changed capture detection, actual parametric training and frozen EXE dispatch. CPU only; mono 48 kHz; single continuous control; GUI cannot cancel a running training cycle yet. The host remains a complementary executable. Standalone generated VST3, conventional FIR/IIR fitting, and independent blind verification are still pending.
