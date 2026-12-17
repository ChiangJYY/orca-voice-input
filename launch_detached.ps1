param(
    [switch]$Restart,
    [int]$VerifySeconds = 3
)

$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Pythonw = Join-Path $ProjectRoot '.venv\Scripts\pythonw.exe'
$MainPy = Join-Path $ProjectRoot 'main.py'

if (-not (Test-Path $Pythonw)) {
    throw "未找到虚拟环境解释器: $Pythonw"
}
if (-not (Test-Path $MainPy)) {
    throw "未找到入口脚本: $MainPy"
}

function Get-VoiceInputProcesses {
    $escapedRoot = [regex]::Escape($ProjectRoot)
    Get-CimInstance Win32_Process | Where-Object {
        ($_.Name -match '^pythonw?\.exe$') -and
        ($_.CommandLine -match 'main\.py') -and
        ($_.CommandLine -match $escapedRoot -or $_.CommandLine -match 'voice_input')
    }
}

$existing = @(Get-VoiceInputProcesses)
if ($existing.Count -gt 0) {
    if (-not $Restart) {
        $pids = ($existing | Select-Object -ExpandProperty ProcessId) -join ', '
        Write-Host "voice_input 已在运行中 (PID: $pids)，如需重启请加 -Restart。"
        exit 0
    }
    Write-Host "正在停止旧的 voice_input 进程..."
    foreach ($proc in $existing) {
        try {
            Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue
        } catch {}
    }
    $deadline = (Get-Date).AddSeconds(5)
    while ((Get-Date) -lt $deadline) {
        $left = @(Get-VoiceInputProcesses)
        if ($left.Count -eq 0) { break }
        Start-Sleep -Milliseconds 200
    }
}

$cmdLine = "`"$Pythonw`" `"$MainPy`""
$expectedSessionId = (Get-Process -Id $PID).SessionId
if ($expectedSessionId -le 0) {
    $explorerProc = Get-Process -Name explorer -ErrorAction SilentlyContinue | Where-Object { $_.SessionId -gt 0 } | Select-Object -First 1
    if ($explorerProc) {
        $expectedSessionId = [int]$explorerProc.SessionId
    } else {
        $expectedSessionId = 1
    }
}

$launchMethod = ''
$launcherPid = 0

function Start-ViaInteractiveScheduledTask {
    $taskName = 'OrcaVoiceInputLaunch_' + [guid]::NewGuid().ToString('N').Substring(0, 10)
    $currentUser = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    $action = New-ScheduledTaskAction -Execute $Pythonw -Argument "`"$MainPy`"" -WorkingDirectory $ProjectRoot
    $principal = New-ScheduledTaskPrincipal -UserId $currentUser -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit (New-TimeSpan -Days 0) `
        -MultipleInstances IgnoreNew
    try {
        Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
        Start-ScheduledTask -TaskName $taskName
        Start-Sleep -Milliseconds 800
    } finally {
        Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction SilentlyContinue | Out-Null
    }
}

# 首选交互式 Windows 计划任务（LogonType=Interactive, RunLevel=Limited）：
# 由系统 Task Scheduler 服务（svchost.exe）在当前登录用户的交互桌面 Session 1（Medium IL，与 explorer.exe 一致）拉起，
# 100% 彻底脱离调用方/Orca/Worker 的 JobObject（严禁使用进程内 Shell.Application.ShellExecute，其会继承调用方 JobObject 导致 Worker 退出即被杀！）。
try {
    Start-ViaInteractiveScheduledTask
    $launchMethod = 'ScheduledTask:Interactive'
} catch {
    Write-Warning "交互式计划任务拉起失败（$($_.Exception.Message)），回退到 WMI Win32_Process.Create..."
    $res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine      = $cmdLine
        CurrentDirectory = $ProjectRoot
    }
    if ($res.ReturnValue -eq 0 -and $res.ProcessId) {
        $launchMethod = 'WMI:Win32_Process.Create'
        $launcherPid = [int]$res.ProcessId
    } else {
        throw "WMI Win32_Process.Create 返回错误码: $($res.ReturnValue)"
    }
}

if ($VerifySeconds -gt 0) {
    Start-Sleep -Seconds $VerifySeconds
}

$running = @(Get-VoiceInputProcesses)
if ($running.Count -eq 0 -and $launchMethod -eq 'ScheduledTask:Interactive') {
    Write-Warning "计划任务拉起后未检测到进程，回退到 WMI Win32_Process.Create..."
    $res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine      = $cmdLine
        CurrentDirectory = $ProjectRoot
    }
    if ($res.ReturnValue -eq 0 -and $res.ProcessId) {
        $launchMethod = 'WMI:Win32_Process.Create'
        $launcherPid = [int]$res.ProcessId
    }
    if ($VerifySeconds -gt 0) {
        Start-Sleep -Seconds $VerifySeconds
    }
    $running = @(Get-VoiceInputProcesses)
}

if ($running.Count -eq 0) {
    throw "独立拉起后未检测到存活的 voice_input 进程（method=$launchMethod, launcherPid=$launcherPid）"
}

$badSession = @($running | Where-Object { [int]$_.SessionId -le 0 })
if ($badSession.Count -gt 0) {
    throw "检测到 voice_input 运行在非交互 Session 0（PID=$($badSession.ProcessId -join ',')），托盘和悬浮窗将不可见！"
}

# 严格确认进程父链不是当前 PowerShell（防止继承调用方 JobObject）
$badParent = @($running | Where-Object { [int]$_.ParentProcessId -eq $PID })
if ($badParent.Count -gt 0) {
    throw "检测到 voice_input 直接挂在当前 PowerShell(PID=$PID) 下，存在被 Worker JobObject 回收风险！"
}

$info = $running | ForEach-Object {
    $parentProc = Get-Process -Id $_.ParentProcessId -ErrorAction SilentlyContinue
    $pName = if ($parentProc) { $parentProc.ProcessName } else { 'unknown' }
    "PID=$($_.ProcessId) PPID=$($_.ParentProcessId)($pName) Session=$($_.SessionId) Exe=$($_.Name)"
}
Write-Host "voice_input 已独立常驻启动 ($launchMethod, expectedSession=$expectedSessionId, launcherPid=$launcherPid): $($info -join ' | ')"
