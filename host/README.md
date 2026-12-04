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
