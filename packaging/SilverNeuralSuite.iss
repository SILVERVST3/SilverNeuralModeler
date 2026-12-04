#define AppName "Silver Neural Suite"
#define AppVersion "1.1.0-preview"
[Setup]
AppId={{9E66F036-C94C-4A08-A8E1-DB70E54F2D1B}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=SilverVST3
DefaultDirName={autopf}\SilverVST3\Silver Neural Suite
DefaultGroupName=Silver Neural Suite
DisableProgramGroupPage=yes
OutputDir=..\installer-output
OutputBaseFilename=Silver-Neural-Suite-1.1.0-preview-Windows-x64
Compression=lzma2/fast
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
WizardStyle=modern
UninstallDisplayIcon={app}\Modeler\SilverNeuralModeler.exe
CloseApplications=yes
RestartApplications=no

[Tasks]
Name: "vst3"; Description: "Install Silver Neural Player VST3"; Flags: checkedonce
Name: "desktopicon"; Description: "Create desktop shortcut"; Flags: unchecked

[Files]
Source: "..\dist\SilverNeuralModeler\*"; DestDir: "{app}\Modeler"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\release-stage\Examples\*"; DestDir: "{app}\Examples"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\release-stage\Docs\*"; DestDir: "{app}\Docs"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\release-stage\VST3\Silver Neural Player.vst3\*"; DestDir: "{commoncf64}\VST3\Silver Neural Player.vst3"; Tasks: vst3; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Silver Neural Modeler"; Filename: "{app}\Modeler\SilverNeuralModeler.exe"; WorkingDir: "{app}\Modeler"
Name: "{group}\Demo models"; Filename: "{app}\Examples"
Name: "{group}\Documentation"; Filename: "{app}\Docs"
Name: "{autodesktop}\Silver Neural Modeler"; Filename: "{app}\Modeler\SilverNeuralModeler.exe"; WorkingDir: "{app}\Modeler"; Tasks: desktopicon

[Run]
Filename: "{app}\Modeler\SilverNeuralModeler.exe"; Description: "Open Silver Neural Modeler"; Flags: nowait postinstall skipifsilent runasoriginaluser
