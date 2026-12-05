$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
function Check-Exit { if ($LASTEXITCODE -ne 0) { throw "Command failed: $LASTEXITCODE" } }

# Run after validated VST3 build, in a CPU PyTorch environment.
$bundle = "build-player/SilverNeuralPlayer_artefacts/Release/VST3/Silver Neural Player.vst3"
if (-not (Test-Path -LiteralPath $bundle)) { throw "Validated VST3 bundle missing" }
python -m pip install -r requirements-gui.txt -r packaging/requirements-build.txt
Check-Exit
python -m pip check
Check-Exit
python -m PyInstaller --noconfirm --clean --onedir --console --name SilverNeuralModeler --add-data "player:player" --add-data "project_template:project_template" suite.py
Check-Exit
$exe = (Resolve-Path "dist/SilverNeuralModeler/SilverNeuralModeler.exe").Path
$hostExe = Get-ChildItem build-player -Recurse -Filter SilverPluginHost.exe | Where-Object { $_.Directory.Name -eq 'Release' } | Select-Object -First 1
if (-not $hostExe) { throw 'Native host EXE missing' }
Copy-Item -LiteralPath $hostExe.FullName -Destination "dist/SilverNeuralModeler/SilverPluginHost.exe"
$native = (Resolve-Path "dist/SilverNeuralModeler/SilverPluginHost.exe").Path
& $native inspect (Resolve-Path -LiteralPath $bundle).Path "frozen-host-classes.json"
Check-Exit
$env:QT_QPA_PLATFORM = 'offscreen'
& $exe --smoke-test
Check-Exit
& $exe --worker demo_parametric "frozen-check/captures" --seconds 1
Check-Exit
& $exe --worker train_parametric "frozen-check/captures/captures.json" --output "frozen-check/run" --epochs 1 --steps 4 --batch 2 --length 256 --threads 2
Check-Exit
& $exe --worker export_model "frozen-check/run/best.pt" "frozen-check/demo.snm"
Check-Exit
& $exe --worker capture_audio render "frozen-check/run/best.pt" "frozen-check/captures/dry_0.wav" "frozen-check/render.wav" --drive 0.5
Check-Exit
& $exe --worker match_audio "frozen-check/captures/wet_0.wav" "frozen-check/render.wav" "frozen-check/matched.wav"
Check-Exit
& $exe --worker auto_train "frozen-check/captures" "frozen-check/auto-train" --epochs 1 --steps 4 --batch 2 --length 256 --threads 2 --alignment-confirmed
Check-Exit
if (-not (Test-Path "frozen-check/auto-train/auto_train_report.json")) { throw "Auto Trainer report missing" }
& $exe --worker auto_refine "frozen-check/captures" "frozen-check/refinement" --epochs 1 --steps 2 --batch 2 --length 256 --threads 2 --rounds 2 --alignment-confirmed
Check-Exit
if (-not (Test-Path "frozen-check/refinement/refinement_report.json")) { throw "Refinement report missing" }
& $exe --worker project_generator "frozen-check/refinement" "frozen-check/generated" --name "Silver CI Generated" --code Gci1 --authorized --experimental
Check-Exit
if (-not (Test-Path "frozen-check/generated/EmbeddedModel.h")) { throw "Generated model header missing" }
& $exe --worker demo_dynamics "frozen-check/dynamics" --seconds 2
Check-Exit
& $exe --worker train_dynamics "frozen-check/dynamics/train_dry.wav" "frozen-check/dynamics/train_wet.wav" "frozen-check/dynamics/validation_dry.wav" "frozen-check/dynamics/validation_wet.wav" --output "frozen-check/recurrent" --epochs 1 --steps 2 --batch 2 --length 256 --warmup 512 --threads 2 --delay 0 --val-delay 0
Check-Exit
& $exe --worker export_model "frozen-check/recurrent/best.pt" "frozen-check/recurrent.snm"
Check-Exit
New-Item -ItemType Directory -Force release-stage/Docs,release-stage/VST3 | Out-Null
Copy-Item -LiteralPath $bundle -Destination release-stage/VST3 -Recurse
Copy-Item README.md,ETAPA*.md,packaging/DISTRIBUTION_NOTICE.txt -Destination release-stage/Docs
Copy-Item host/README.md -Destination release-stage/Docs/HostLab.md
python packaging/build_demo_models.py release-stage/Examples
Check-Exit
# Keep license notices present in the installed Python dependencies, without claiming
# that this is a complete legal audit.
python packaging/collect_notices.py release-stage/Docs/ThirdParty
Check-Exit
$iscc = Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"
if (-not (Test-Path $iscc)) { throw "Inno Setup 6 is required" }
& $iscc packaging/SilverNeuralSuite.iss
Check-Exit
