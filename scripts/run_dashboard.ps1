#requires -version 5.1
<#
.SYNOPSIS
    AIC · 跑道级危险天气临近预警看板 —— 一键启动器。

.DESCRIPTION
    自动完成：解释器选择（需同时满足「能 import torch」与「numpy >= 2」，否则读不了
    数据集发布的 npy）、数据/权重/归一化参数定位、端口占用处理、命令拼装与回显。
    支持「回放」与「实时」两种模式。

    设计取舍：
      · 不做 venv/pip 安装，也不改任何数据 —— 只负责"把正确的命令用正确的参数跑起来"；
      · 所有可调项都有默认值，双击 dashboard.bat 即可启动；
      · 启动前打印一份"本次实际使用的配置"，便于复现与写进测试报告。

.PARAMETER Profile
    full   = 完整数据集（连续 15 分钟滑窗，16264 帧，推荐）
    subset = 抽样子集（间隔约 7 小时，仅联调用）

.PARAMETER Mode
    replay = 历史逐帧回放（键盘驱动）
    live   = 实时流（SSE 推送，观测攒帧 → 真实推理）

.PARAMETER LiveRate
    每条观测的间隔秒数。900 = 1:1 真实 15 分钟节奏；小于 900 = 调度压缩。

.EXAMPLE
    .\scripts\run_dashboard.ps1
    完整数据集 + 回放模式，自动选端口并打开浏览器。

.EXAMPLE
    .\scripts\run_dashboard.ps1 -Mode live -LiveRate 30 -Airport ZBAD -From 400
    录屏用：压缩 30 倍，从 ZBAD 危险事件前 12 条观测开始实时推送。

.EXAMPLE
    .\scripts\run_dashboard.ps1 -Check
    只体检环境与数据，不启动服务。
#>
[CmdletBinding()]
param(
    [ValidateSet('full', 'subset')]
    [string]$Profile = 'full',

    [ValidateSet('replay', 'live')]
    [string]$Mode = 'replay',

    [ValidateSet('train', 'val', 'test')]
    [string]$Split = 'test',

    [int]$Port = 8848,

    [string]$DataDir = '',
    #: 权重路径。用 train_full 训出来的新权重时传 weights\full\risk_best.pth
    [string]$Checkpoint = 'weights\risk_best.pth',
    #: 归一化参数路径。留空则按 Profile 自动探测
    [string]$Bounds = '',

    [ValidateSet('auto', 'cpu', 'cuda')]
    [string]$Device = 'cpu',

    # ---- 实时模式 ----
    # 默认 3 秒/条观测（相对真实 15 分钟间隔压缩 300×），让坐在屏幕前能看见变化。
    # 这个默认值必须放在这里、而不是 dashboard.bat：-LiveRate 只有配合 -Mode live
    # 才会被转成 --live-rate 传给 Python，而"默认启动、再在界面里点【实时】"是
    # 最常见的用法 —— 那种情况下 bat 传的参数会被忽略，回落到服务端自己的 30 秒。
    [double]$LiveRate = 3,
    [string]$Airport = '',
    [int]$From = -1,
    [switch]$NoLoop,

    # ---- 其他 ----
    [int]$Limit = 0,
    [switch]$Warm,
    [switch]$NoBrowser,
    [switch]$Check,
    [switch]$Help
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# 控制台设为 UTF-8，否则 Python 输出的中文在 GBK 控制台下会乱码
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch {}
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'

# ------------------------------------------------------------------ 输出样式

function Write-Head([string]$Text) {
    Write-Host ''
    Write-Host ('  ' + $Text) -ForegroundColor Cyan
    Write-Host ('  ' + ('-' * 68)) -ForegroundColor DarkGray
}
function Write-Item([string]$Key, [string]$Value, [string]$Color = 'Gray') {
    Write-Host ('  {0,-14}' -f $Key) -NoNewline -ForegroundColor DarkGray
    Write-Host $Value -ForegroundColor $Color
}
function Write-Warn2([string]$Text) { Write-Host ('  ! ' + $Text) -ForegroundColor Yellow }
function Write-Bad([string]$Text) { Write-Host ('  x ' + $Text) -ForegroundColor Red }

function Show-Usage {
    Write-Host ''
    Write-Host '  AIC 看板启动器 · 用法' -ForegroundColor White
    Write-Host '  ====================================================================' -ForegroundColor DarkGray
    @'
  最常用（直接跑，不用带参数）：
    .\dashboard.bat
        完整数据集 + 回放模式，自动挑端口并打开浏览器

  实时演示（录屏推荐）：
    .\dashboard.bat -Mode live -LiveRate 30 -Airport ZBAD -From 400
        压缩 30 倍；从 ZBAD 危险事件（i=412）前 12 条观测开始推

  真实节奏（1:1，15 分钟一条观测）：
    .\dashboard.bat -Mode live -LiveRate 900 -Airport ZBAD -From 400

  只体检不启动：
    .\dashboard.bat -Check

  ---------------------------------------------------------------- 参数
  -Profile   full | subset      完整数据集(默认) / 抽样子集(联调)
  -Mode      replay | live      历史回放(默认) / 实时流
  -Split     train|val|test     数据划分，默认 test
  -Port      8848               端口被占会自动顺延
  -DataDir   <路径>             覆盖数据目录（默认自动探测完整数据集）
  -Checkpoint weights\risk_best.pth   留空则随机初始化（仅联调）
  -Bounds    <路径>             默认 full 用 bounds_full.json
  -Device    auto|cpu|cuda      默认 cpu（本机 torch 为 +cpu 版）
  -Limit     0                  每机场最多载入帧数，0=全部
  -Warm                         启动时预热全部预测（录屏用，避免首访卡顿）

  实时相关：
  -LiveRate  30                 每条观测间隔秒数；900 = 1:1 真实 15 分钟节奏
  -Airport   ZBAD               实时流机场（建议只跑一个）
  -From      400                从机场内第 N 帧开始（配合危险帧坐标）
  -NoLoop                       播到末帧停止（默认循环）

  其他：
  -NoBrowser                    不自动开浏览器
  -Help                         显示本帮助

  ---------------------------------------------------------------- 说明
  · 危险帧坐标（完整数据集 test 段，i = 机场内序号）：
      ZBAD  i=412, 455, 508, 551, 603, 838
      ZBAA  i=454, 508, 551, 892, 935, 988, 1030
      ZSPD  i=25, 263, 313, 359, 409, 1082
  · 演示起点取「危险帧 - 12」即可看到完整的风险抬升过程
  · 可用环境变量覆盖探测：AIC_FULL_DATA（数据集目录）、AIC_PYTHON（解释器）
'@ | ForEach-Object { Write-Host $_ -ForegroundColor Gray }
    Write-Host ''
}

# ------------------------------------------------------------------ 环境体检

function Get-PythonPath {
    # 判据有两条，缺一不可：
    #   1) 能 import torch（界面要跑推理）
    #   2) numpy 主版本 >= 2
    # 第 2 条是硬要求：数据集发布的 .npy 是 **numpy 2.x 序列化**的，内部引用
    # `numpy._core`；numpy 1.x 载入会直接抛 ModuleNotFoundError。
    # 只验第 1 条会挑到"有 torch 但读不了数据"的解释器 —— 这正是此前的故障。
    #
    # 本机实测：
    #   py     = 3.13 + numpy 2.3.1 + torch 2.9.0+cpu     → 满足，用它
    #   python = 3.8  + numpy 1.22.3 + torch 2.1.0+cu118  → numpy 太旧，不能用
    # 单行 + 只用单引号：PowerShell 把参数传给原生 exe 时会吞掉双引号，
    # 多行 here-string 也会被拆坏，故这里刻意压成一行、内部不用 "。
    $probe = "import sys,numpy,torch;print(sys.version.split()[0],torch.__version__,numpy.__version__);sys.exit(0 if int(numpy.__version__.split('.')[0])>=2 else 3)"
    $cands = @()
    if ($env:AIC_PYTHON) { $cands += $env:AIC_PYTHON }
    $cands += 'py'
    $cands += 'python'

    $script:PyRejected = @()
    foreach ($c in ($cands | Select-Object -Unique)) {
        if (-not $c) { continue }
        $exe = $c
        if (-not (Test-Path $c)) {
            $cmd = Get-Command $c -ErrorAction SilentlyContinue
            if (-not $cmd) { continue }
            $exe = $cmd.Source
        }
        try {
            $out = & $exe -c $probe 2>$null
            if ($LASTEXITCODE -eq 0 -and $out) {
                return @{ Exe = $exe; Info = ($out | Select-Object -First 1) }
            }
            if ($out) {
                $script:PyRejected += "$exe  →  $($out | Select-Object -First 1)（numpy < 2，读不了已发布 npy）"
            } else {
                $script:PyRejected += "$exe  →  无法 import torch/numpy"
            }
        } catch {
            $script:PyRejected += "$exe  →  $($_.Exception.Message)"
        }
    }
    return $null
}

function Test-PortFree([int]$P) {
    try {
        $l = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $P)
        $l.Start(); $l.Stop(); return $true
    } catch { return $false }
}

function Get-FreePort([int]$Start, [int]$Max = 40) {
    for ($i = 0; $i -lt $Max; $i++) {
        if (Test-PortFree ($Start + $i)) { return ($Start + $i) }
    }
    return 0
}

function Test-DataDir([string]$Path) {
    return ($Path -and (Test-Path (Join-Path $Path 'ZBAA_train.npy')))
}

function Find-FullData {
    # git-annex 快照目录名是内容哈希，数据集重新拉取后哈希会变，故按结构探测而非写死。
    $bases = @()
    if ($env:AIC_FULL_DATA) { $bases += $env:AIC_FULL_DATA }
    $bases += (Join-Path (Split-Path -Parent $Root) 'datasets--1yunyi--AeroWF')

    foreach ($b in $bases) {
        if (-not $b -or -not (Test-Path $b)) { continue }
        # 形态 A：直接就是含 ZBAA_train.npy 的目录
        if (Test-DataDir $b) { return (Resolve-Path $b).Path }
        # 形态 B：<base>/processed
        $p = Join-Path $b 'processed'
        if (Test-DataDir $p) { return (Resolve-Path $p).Path }
        # 形态 C：HuggingFace / git-annex 快照 <base>/snapshots/<rev>/processed
        $snap = Join-Path $b 'snapshots'
        if (Test-Path $snap) {
            foreach ($rev in (Get-ChildItem $snap -Directory -ErrorAction SilentlyContinue)) {
                $inner = Join-Path $rev.FullName 'processed'
                if (Test-DataDir $inner) { return (Resolve-Path $inner).Path }
            }
        }
    }
    return $null
}

# ------------------------------------------------------------------ 体检

if ($Help) { Show-Usage; exit 0 }

Write-Host ''
Write-Host '  ====================================================================' -ForegroundColor DarkGray
Write-Host '   AIC · 跑道级危险天气临近预警看板' -ForegroundColor White
Write-Host '  ====================================================================' -ForegroundColor DarkGray

Write-Head '环境'

$py = Get-PythonPath
if (-not $py) {
    Write-Bad '找不到可用的 Python 解释器。'
    Write-Host '    需要同时满足：能 import torch，且 numpy >= 2。' -ForegroundColor DarkGray
    Write-Host '    （数据集发布的 .npy 是 numpy 2.x 序列化的，numpy 1.x 载入会报 numpy._core 缺失）' -ForegroundColor DarkGray
    foreach ($r in $script:PyRejected) { Write-Host "      x $r" -ForegroundColor DarkGray }
    Write-Host '    用环境变量 AIC_PYTHON 可指定解释器路径。' -ForegroundColor DarkGray
    exit 1
}
Write-Item '解释器' "$($py.Exe)  ($($py.Info))" 'Green'

if ($Device -eq 'cuda') {
    $cuda = & $py.Exe -c "import torch;print(int(torch.cuda.is_available()))" 2>$null
    if ($cuda -ne '1') {
        Write-Warn2 '指定了 -Device cuda，但当前 torch 是用不了 GPU 的（本机是 +cpu 版）。'
        Write-Host '    改用 cpu 继续；要上卡需重装 CUDA 版 torch（有改动现有环境的风险）。' -ForegroundColor DarkGray
        $Device = 'cpu'
    }
}

# ------------------------------------------------------------------ 数据与参数

Write-Head '数据与权重'

$profileNote = ''
if (-not $DataDir) {
    if ($Profile -eq 'full') {
        $found = Find-FullData
        if ($found) {
            $DataDir = $found
        } else {
            Write-Warn2 '没找到完整数据集，自动回退到 subset/finetune。'
            Write-Host '    可设环境变量 AIC_FULL_DATA 指向数据集目录，或用 -DataDir 指定。' -ForegroundColor DarkGray
            $Profile = 'subset'
        }
    }
    if (-not $DataDir) { $DataDir = 'subset\finetune' }
}

if (-not (Test-Path $DataDir)) {
    Write-Bad "数据目录不存在：$DataDir"
    exit 1
}
$DataDir = (Resolve-Path $DataDir).Path

$npy = @(Get-ChildItem $DataDir -Filter '*_train.npy' -File -ErrorAction SilentlyContinue)
if ($npy.Count -eq 0) {
    Write-Bad "目录里没有 *_train.npy：$DataDir"
    exit 1
}
$airports = ($npy | ForEach-Object { $_.Name.Split('_')[0] } | Sort-Object -Unique)

# 归一化参数：完整数据集优先用按完整 train 段拟合的那份
if (-not $Bounds) {
    if ($Profile -eq 'full' -and (Test-Path 'weights\bounds_full.json')) {
        $Bounds = 'weights\bounds_full.json'
    } else {
        $Bounds = 'weights\bounds.json'
    }
}

if (-not (Test-Path $Checkpoint)) {
    Write-Warn2 "权重不存在：$Checkpoint —— 将使用随机初始化，界面会标注『结果无意义』。仅用于联调。"
    $Checkpoint = ''
}
if ($Bounds -and -not (Test-Path $Bounds)) {
    Write-Warn2 "归一化参数不存在：$Bounds —— val/test 上会在本 split 重新拟合（信息泄漏）。"
    $Bounds = ''
}

Write-Item '数据目录' $DataDir 'Gray'
Write-Item '数据集' $(if ($Profile -eq 'full') { '完整数据集（连续 15 分钟滑窗）' } else { '抽样子集（非连续滑窗，间隔以界面提示为准）' }) $(if ($Profile -eq 'full') { 'Green' } else { 'Yellow' })
Write-Item '机场' ($airports -join ', ')
Write-Item '划分' $Split
Write-Item '权重' $(if ($Checkpoint) { $Checkpoint } else { '(随机初始化 · 仅联调)' }) $(if ($Checkpoint) { 'Gray' } else { 'Yellow' })
Write-Item '归一化' $(if ($Bounds) { $Bounds } else { '(未提供 · 会泄漏)' }) $(if ($Bounds) { 'Gray' } else { 'Yellow' })
Write-Item '设备' $Device
if ($Limit -gt 0) { Write-Item '帧数上限' "$Limit 帧/机场" }

# ------------------------------------------------------------------ 端口

Write-Head '服务'

$free = Get-FreePort $Port
if ($free -eq 0) {
    Write-Bad "从 $Port 开始连续 40 个端口都被占用，请用 -Port 指定别的端口。"
    exit 1
}
if ($free -ne $Port) { Write-Warn2 "端口 $Port 被占用，改用 $free。" }
$Port = $free
$url = "http://127.0.0.1:$Port/"

# ------------------------------------------------------------------ 拼命令

$argList = @(
    '-m', 'aic.web',
    '--data_dir', $DataDir,
    '--split', $Split,
    '--device', $Device,
    '--port', "$Port",
    '--host', '127.0.0.1'
)
if ($Checkpoint) { $argList += @('--checkpoint', $Checkpoint) }
if ($Bounds) { $argList += @('--bounds', $Bounds) }
if ($Limit -gt 0) { $argList += @('--limit', "$Limit") }
if ($Warm) { $argList += '--warm' }

# 节奏始终传给服务端。它同时是服务端的默认节奏，所以"默认启动、之后在界面里
# 点【实时】"也能拿到这里设定的值，而不会回落到服务端内置默认。
$argList += @('--live-rate', "$LiveRate")

if ($Mode -eq 'live') {
    if ($Airport) { $argList += @('--live-icao', $Airport.ToUpper()) }
    if ($From -ge 0) { $argList += @('--live-from', "$From") }
    if ($NoLoop) { $argList += '--no-loop' }
}

$preview = (Split-Path -Leaf $py.Exe) + ' ' + ($argList -join ' ')
Write-Item '模式' $(if ($Mode -eq 'live') { '实时流（SSE 推送 · 观测攒帧 → 真实推理）' } else { '历史回放（键盘逐帧）' }) 'Green'
if ($Mode -eq 'live') {
    $rateNote = if ([math]::Abs($LiveRate - 900) -lt 1) { '1:1 真实节奏（15 分钟/条）' } else { "调度压缩 $([math]::Round(900/$LiveRate))×（$LiveRate 秒/条）" }
    Write-Item '实时节奏' $rateNote 'Green'
    if ($From -ge 0) { Write-Item '起始帧' "i=$From" }
    if ($Airport) { Write-Item '机场' $Airport.ToUpper() }
}

$replayUrl = "$url"
$liveUrl = "${url}?mode=live" + $(if ($Airport) { "&icao=$($Airport.ToUpper())" } else { '' })

Write-Head '访问地址'
Write-Item '回放' $replayUrl 'White'
Write-Item '实时' $liveUrl 'White'
if ($From -ge 0 -and $Airport) {
    Write-Item '深链' "$url`?icao=$($Airport.ToUpper())&i=$From" 'White'
}
Write-Host ''
Write-Host '  按键   ← → 逐帧 · Space 播放/暂停 · D 危险帧 · A 切机场 · L 回放/实时 · Esc 关抽屉' -ForegroundColor DarkGray
Write-Host '  ⚙ 数据与口径  在界面右上角（阈值占位说明、跑道方位假设、采样密度）' -ForegroundColor DarkGray
Write-Host ''
Write-Host "  实际命令： $preview" -ForegroundColor DarkGray
Write-Host ''

if ($Check) {
    Write-Host '  -Check 指定，仅体检不启动。' -ForegroundColor Green
    Write-Host ''
    exit 0
}

# ------------------------------------------------------------------ 启动

if (-not $NoBrowser) {
    # 服务就绪后再开浏览器，避免打开过早白屏
    $job = Start-Job -ScriptBlock {
        param($u)
        for ($i = 0; $i -lt 60; $i++) {
            Start-Sleep -Milliseconds 500
            try { Invoke-WebRequest $u -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process $u; return }
            catch {}
        }
    } -ArgumentList $replayUrl
}

try {
    & $py.Exe @argList
    $code = $LASTEXITCODE
} finally {
    if ($job) { Remove-Job $job -Force -ErrorAction SilentlyContinue }
}

Write-Host ''
if ($code -ne 0) {
    Write-Bad "服务退出，代码 $code"
    Write-Host '  常见原因：端口被占用（用 -Port 换一个）、数据目录不含 *_train.npy、权重与数据形状不匹配。' -ForegroundColor DarkGray
} else {
    Write-Host '  已停止。' -ForegroundColor Green
}
Write-Host ''
if ($Host.Name -eq 'ConsoleHost' -and -not $env:AIC_NO_PAUSE) {
    Write-Host '  按回车键关闭…' -ForegroundColor DarkGray
    [void](Read-Host)
}
