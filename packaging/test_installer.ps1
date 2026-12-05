$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$setup = (Get-ChildItem installer-output -Filter "Silver-Neural-Suite-*.exe" | Select-Object -First 1).FullName
if (-not $setup) { throw "Installer missing" }
$target = Join-Path $env:RUNNER_TEMP "SilverSuiteInstall"
$markerDir = Join-Path $env:LOCALAPPDATA "SilverVST3\Silver Neural Suite\Projects"
$marker = Join-Path $markerDir "ci-preserve-$(New-Guid).txt"
New-Item -ItemType Directory -Force $markerDir | Out-Null
Set-Content -LiteralPath $marker -Value 'preserve'
$p = Start-Process -FilePath $setup -ArgumentList @('/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART','/TASKS=vst3',('/DIR="' + $target + '"')) -Wait -PassThru
if ($p.ExitCode -ne 0) { throw "Install failed: $($p.ExitCode)" }
$exe = Join-Path $target "Modeler\SilverNeuralModeler.exe"
if (-not (Test-Path $exe)) { throw "Installed EXE missing" }
if (-not (Test-Path (Join-Path $target "Examples\drive_mlp_synthetic.snm"))) { throw "Demo model missing" }
$vst3 = Join-Path $env:CommonProgramFiles "VST3\Silver Neural Player.vst3"
if (-not (Test-Path $vst3)) { throw "Installed VST3 missing" }
$native = Join-Path $target "Modeler\SilverPluginHost.exe"
if (-not (Test-Path $native)) { throw 'Installed host EXE missing' }
$checkDir = Join-Path $env:RUNNER_TEMP "SilverHostInstalledCheck"
& $exe --worker host_capture capture $native $vst3 $checkDir --seconds 10 --authorized --analyze
if ($LASTEXITCODE -ne 0) { throw 'Installed host capture failed' }
$analysis = Get-Content (Join-Path $checkDir 'analysis/analyzer_report.json') -Raw | ConvertFrom-Json
if ($analysis.classification -ne 'linear_flat') { throw 'Installed host analysis mismatch' }
$fitDir = Join-Path $env:RUNNER_TEMP 'SilverHostInstalledFIR'
& $exe --worker fir_fit $checkDir $fitDir --alignment-confirmed
if ($LASTEXITCODE -ne 0) { throw 'Installed FIR fit failed' }
if (-not (Test-Path (Join-Path $fitDir 'model.snm'))) { throw 'Unity FIR did not meet target' }
Remove-Item -LiteralPath $fitDir -Recurse -Force
$iirDir = Join-Path $env:RUNNER_TEMP 'SilverHostInstalledIIR'
& $exe --worker iir_fit $checkDir $iirDir --alignment-confirmed
if ($LASTEXITCODE -ne 0) { throw 'Installed IIR fit failed' }
if (-not (Test-Path (Join-Path $iirDir 'model.snm'))) { throw 'Unity IIR did not meet target' }
Remove-Item -LiteralPath $iirDir -Recurse -Force
$env:QT_QPA_PLATFORM = 'offscreen'
& $exe --smoke-test
if ($LASTEXITCODE -ne 0) { throw "Installed app smoke test failed" }
$uninstaller = (Get-ChildItem -LiteralPath $target -Filter 'unins*.exe' | Select-Object -First 1).FullName
$p = Start-Process -FilePath $uninstaller -ArgumentList @('/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART') -Wait -PassThru
if ($p.ExitCode -ne 0) { throw "Uninstall failed" }
if (-not (Test-Path $marker)) { throw "User project was deleted" }
if (Test-Path $exe) { throw "Installed app was not removed" }
if (Test-Path $native) { throw "Installed host was not removed" }
Remove-Item -LiteralPath $checkDir -Recurse -Force
if (Test-Path $vst3) { throw "VST3 was not removed" }
Remove-Item -LiteralPath $marker
Write-Host 'Installer and uninstall smoke test passed'
