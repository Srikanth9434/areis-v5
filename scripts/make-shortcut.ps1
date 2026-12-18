# Creates AREIS.lnk (opens the app with no console window, with the AREIS icon).
#   powershell -ExecutionPolicy Bypass -File scripts\make-shortcut.ps1            # in the project folder
#   powershell -ExecutionPolicy Bypass -File scripts\make-shortcut.ps1 -Desktop   # also on your Desktop
param([switch]$Desktop)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$targets = @(Join-Path $root "AREIS.lnk")
if ($Desktop) { $targets += Join-Path ([Environment]::GetFolderPath("Desktop")) "AREIS.lnk" }

$shell = New-Object -ComObject WScript.Shell
foreach ($path in $targets) {
    $lnk = $shell.CreateShortcut($path)
    $lnk.TargetPath = Join-Path $root ".venv\Scripts\pythonw.exe"
    $lnk.Arguments = "-m areis.app"
    $lnk.WorkingDirectory = $root
    $lnk.IconLocation = (Join-Path $root "areis\ui\areis.ico") + ",0"
    $lnk.Description = "AREIS voice/text PC agent"
    $lnk.Save()
    Write-Host "Created $path"
}
