# Создаёт ярлык "Analyzer" на рабочем столе с иконкой icon.ico
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$desktop = [Environment]::GetFolderPath('Desktop')
$ws = New-Object -Com WScript.Shell
$lnk = $ws.CreateShortcut((Join-Path $desktop 'Analyzer.lnk'))
$lnk.TargetPath = Join-Path $dir 'run_app.bat'
$lnk.WorkingDirectory = $dir
$lnk.IconLocation = (Join-Path $dir 'icon.ico') + ',0'
$lnk.Description = 'Analyzer - speech restoration'
$lnk.Save()
Write-Host "Created: $(Join-Path $desktop 'Analyzer.lnk')"
