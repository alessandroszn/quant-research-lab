; Inno Setup script for Quant Research Lab (design note 6.2).
;
; Compile from the repository root after the PyInstaller build and the notices:
;   ISCC.exe /DAppVersion=0.4.0 packaging\installer.iss
; It packs dist\Quant Research Lab\ into dist\QuantResearchLab-<version>-win64-setup.exe.
;
; Per-user installation, no administrator rights. Uninstalling removes only the program folder
; and the .qrlab association: workspaces (the user's data) and the settings file are never
; touched. The association (design note 14.6c) is a task, ticked by default; its keys go under
; HKCU\Software\Classes (HKA with lowest privileges), so a double click on a project opens it.

#ifndef AppVersion
  #error Pass the version: ISCC.exe /DAppVersion=x.y.z packaging\installer.iss
#endif
#define AppName "Quant Research Lab"
#define AppExe "QuantResearchLab.exe"
#define SourceDir "..\dist\Quant Research Lab"

[Setup]
; Fixed: a new version upgrades the installed one in place. Never change it.
AppId={{5D099139-A0D3-458A-931D-7377A67D1909}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Alessandro Zanichelli
; The installer's own icon (design note 12.4); the programs carry it too.
SetupIconFile=qrlab.ico
; With lowest privileges {autopf} is %LOCALAPPDATA%\Programs.
PrivilegesRequired=lowest
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\dist
OutputBaseFilename=QuantResearchLab-{#AppVersion}-win64-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\{#AppExe}
SetupLogging=yes
; Tells Explorer the .qrlab association changed, so it works without signing out.
ChangesAssociations=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"; InfoBeforeFile: "disclaimer_en.txt"
Name: "italian"; MessagesFile: "compiler:Languages\Italian.isl"; InfoBeforeFile: "disclaimer_it.txt"

[Messages]
english.FinishedLabel=Setup has finished installing [name].%n%nYour settings are kept in %APPDATA%\qrlab\qrlab-app.ini and your workspaces stay where you created them: uninstalling removes neither.
italian.FinishedLabel=L'installazione di [name] è terminata.%n%nLe impostazioni restano in %APPDATA%\qrlab\qrlab-app.ini e i workspace dove li hai creati: la disinstallazione non li rimuove.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "associate"; Description: "{cm:AssocFileExtension,{#AppName},.qrlab}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Registry]
; .qrlab -> the program's ProgID; removed on uninstall (the keys too, once empty).
Root: HKA; Subkey: "Software\Classes\.qrlab"; ValueType: string; ValueName: ""; ValueData: "QuantResearchLab.Project"; Flags: uninsdeletevalue uninsdeletekeyifempty; Tasks: associate
Root: HKA; Subkey: "Software\Classes\.qrlab\OpenWithProgids"; ValueType: string; ValueName: "QuantResearchLab.Project"; ValueData: ""; Flags: uninsdeletevalue uninsdeletekeyifempty; Tasks: associate
Root: HKA; Subkey: "Software\Classes\QuantResearchLab.Project"; ValueType: string; ValueName: ""; ValueData: "Quant Research Lab project"; Flags: uninsdeletekey; Tasks: associate
Root: HKA; Subkey: "Software\Classes\QuantResearchLab.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#AppExe},0"; Tasks: associate
Root: HKA; Subkey: "Software\Classes\QuantResearchLab.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExe}"" ""%1"""; Tasks: associate

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
