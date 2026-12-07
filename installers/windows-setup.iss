; Inno Setup script for Qwen4 Blackwell Swift Engine & Qwen4 Studio Control Center.
; Supports both Windows x64 (RTX 5090, sm_120a) and Windows ARM64 (RTX Spark N1X / GB10, sm_121a).
;
; Build examples:
;   iscc /DAppVersion=1.0.0 /DTargetProfile=rtx5090-x64 /DStageDir=..\dist\stage-windows-x64-rtx5090 /DOutDir=..\dist installers\windows-setup.iss
;   iscc /DAppVersion=1.0.0 /DTargetProfile=rtx-spark-arm64 /DStageDir=..\dist\stage-windows-arm64-rtx-spark /DOutDir=..\dist installers\windows-setup.iss

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

#ifndef TargetProfile
  #define TargetProfile "rtx5090-x64"
#endif

#if TargetProfile == "rtx-spark-arm64"
  #define AppArchLabel "Windows-ARM64-RTX-Spark"
  #define AppArchAllowed "arm64"
  #define AppArch64Mode "arm64"
  #define AppHardwareDesc "NVIDIA RTX Spark N1X / GB10 (sm_121a)"
#else
  #define AppArchLabel "Windows-x64-RTX5090"
  #define AppArchAllowed "x64compatible"
  #define AppArch64Mode "x64compatible"
  #define AppHardwareDesc "NVIDIA GeForce RTX 5090 (sm_120a)"
#endif

#ifndef StageDir
  #define StageDir "..\dist\stage-" + AppArchLabel
#endif

#ifndef OutDir
  #define OutDir "..\dist"
#endif

[Setup]
AppId={{8E9D5C31-9E44-4A1A-96A0-8A74C9F5B402}
AppName=Qwen4 Blackwell Engine & Studio
AppVersion={#AppVersion}
AppVerName=Qwen4 Blackwell Engine {#AppVersion} ({#AppHardwareDesc})
AppPublisher=swift-qwen-engine
AppPublisherURL=https://github.com/mweinbach/swift-qwen-engine
AppSupportURL=https://github.com/mweinbach/swift-qwen-engine/issues
DefaultDirName={localappdata}\QwenEngine
DefaultGroupName=Qwen4 Blackwell Engine
AllowNoIcons=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed={#AppArchAllowed}
ArchitecturesInstallIn64BitMode={#AppArch64Mode}
OutputDir={#OutDir}
OutputBaseFilename=Qwen4Engine-Setup-{#AppArchLabel}-{#AppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ChangesEnvironment=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "addtopath"; Description: "Add Qwen4 Engine CLI (qwen-engine) to your user PATH"; Flags: checkedonce
Name: "desktopicon"; Description: "Create a Desktop shortcut for Qwen4 Studio"; Flags: unchecked

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Qwen4 Studio"; Filename: "{app}\qwen-studio.exe"; WorkingDir: "{app}"; Comment: "Qwen4-35B-A3B Blackwell Control Center ({#AppHardwareDesc})"; Check: FileExists(ExpandConstant('{app}\qwen-studio.exe'))
Name: "{group}\Qwen4 Engine CLI"; Filename: "powershell.exe"; Parameters: "-NoExit -Command ""Set-Location '{app}'; .\qwen-engine.exe help"""; WorkingDir: "{app}"
Name: "{group}\Download Qwen4 Models (Hugging Face)"; Filename: "powershell.exe"; Parameters: "-NoExit -Command ""Set-Location '{app}'; .\qwen-engine.exe download"""; WorkingDir: "{app}"
Name: "{group}\Uninstall Qwen4 Blackwell Engine"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Qwen4 Studio"; Filename: "{app}\qwen-studio.exe"; WorkingDir: "{app}"; Tasks: desktopicon; Check: FileExists(ExpandConstant('{app}\qwen-studio.exe'))

[Registry]
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Tasks: addtopath; Check: NeedsAddPath(ExpandConstant('{app}'))

[Run]
Filename: "{app}\qwen-engine.exe"; Parameters: "selftest --gpu-only"; WorkingDir: "{app}"; StatusMsg: "Verifying Blackwell CUDA kernels ({#AppHardwareDesc})..."; Flags: runhidden waituntilterminated skipifdoesntexist
Filename: "{app}\qwen-studio.exe"; Description: "Launch Qwen4 Studio (models download automatically on first load)"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent skipifdoesntexist

[Code]
function NeedsAddPath(Param: string): boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + UpperCase(Param) + ';', ';' + UpperCase(OrigPath) + ';') = 0;
end;
