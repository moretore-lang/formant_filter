# Создаёт ярлык "Analyzer" на рабочем столе с иконкой icon.ico
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$desktop = [Environment]::GetFolderPath('Desktop')
$ws = New-Object -Com WScript.Shell
$lnkPath = Join-Path $desktop 'Analyzer.lnk'
if (Test-Path $lnkPath) { Remove-Item $lnkPath -Force }
$lnk = $ws.CreateShortcut($lnkPath)
$lnk.TargetPath = Join-Path $dir 'run_app.bat'
$lnk.WorkingDirectory = $dir
$lnk.IconLocation = (Join-Path $dir 'icon.ico') + ',0'
$lnk.Description = 'Analyzer - speech restoration'
$lnk.Save()
# мягкий сброс кэша иконок Explorer
ie4uinit.exe -show
Write-Host "Created: $lnkPath"
Write-Host "If the icon still looks old, run clear_icon_cache.bat"
