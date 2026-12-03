; Inno Setup 6 script for Airtestry — Offline Windows Installer
; Build via: .\installer\build_installer.ps1

#define MyAppName "Airtestry"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "Airtestry"
#define MyAppURL "https://github.com/BjarkeRauff/Airtestry"
#define StageDir "stage"

[Setup]
AppId={{7D3A7309-B2A5-45CE-9A36-CC376A0411BE}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}

; Per-user install under %LOCALAPPDATA%\Programs\Airtestry (no UAC needed, models/ & outputs/ stay writable)
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes

OutputDir=dist
OutputBaseFilename=AirtestrySetup
Compression=lzma2/normal
SolidCompression=no
; Disk spanning avoids Windows's 2 GB single-PE limit when bundling PyTorch CUDA + Diffusers offline
DiskSpanning=yes
DiskSliceSize=1500000000
SlicesPerDisk=1

WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayName={#MyAppName}
SetupIconFile=..\airtestry\theme\airtestry.ico
UninstallDisplayIcon={app}\airtestry\theme\airtestry.ico

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\main.py"""; WorkingDir: "{app}"; IconFilename: "{app}\airtestry\theme\airtestry.ico"; Comment: "Launch Airtestry 3D Art AI Studio"
Name: "{group}\Airtestry (Console Log)"; Filename: "{app}\LaunchAirtestry.bat"; WorkingDir: "{app}"; IconFilename: "{app}\airtestry\theme\airtestry.ico"; Comment: "Launch Airtestry with terminal log output"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\main.py"""; WorkingDir: "{app}"; IconFilename: "{app}\airtestry\theme\airtestry.ico"; Tasks: desktopicon; Comment: "Launch Airtestry 3D Art AI Studio"

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\main.py"""; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,{#MyAppName}}"; Flags: nowait postinstall skipifsilent
