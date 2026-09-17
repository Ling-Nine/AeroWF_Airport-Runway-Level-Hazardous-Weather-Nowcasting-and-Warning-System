#requires -version 5.1
<#
.SYNOPSIS
    一键手动训练 —— 用完整数据集重训风险分级模型。

.DESCRIPTION
    三步走，每步都可以单独跳过：
      ① 实测本机训练吞吐，给出总耗时估算（不训练，只测速）
      ② 在训练集上拟合归一化 bounds（只读 train，避免泄漏）
      ③ 正式训练，支持断点续训（中断了接着跑，不白费）

    默认输出到独立目录 weights\full\，**不会覆盖现有的 weights\risk_best.pth**，
    这样可以新旧对比，也方便随时退回。

.PARAMETER Epochs
    训练轮数。完整数据集 CPU 上每轮约 10 分钟，默认 20 轮。

.PARAMETER BatchSize
    批大小。CPU 用 16；显存够的话可以调大（8GB 显存建议 32~64）。

.PARAMETER Resume
    从 weights\full\last.pth 续训。中断后重新执行时加上这个开关即可。

.PARAMETER SelectBy
    按哪个验证指标保存最优权重：
      danger_csi  危险类 CSI（业务口径，完整数据集危险类有 226 个，够用）
      f1_macro    宏 F1（全样本口径，最稳）
      accuracy    准确率（不推荐，会被多数类主导）

.EXAMPLE
    .\train_full.bat -Check
    什么都不跑，只体检环境 + 测速 + 估算耗时。

.EXAMPLE
    .\train_full.bat
    默认：完整数据集，20 轮，输出到 weights\full\

.EXAMPLE
    .\train_full.bat -Resume
    中断后接着训。

.EXAMPLE
    .\train_full.bat -DataDir "<别的数据目录>" -Epochs 30 -OutDir weights\full30
#>
[CmdletBinding()]
param(
    [ValidateSet('full', 'subset')]
    [string]$Profile = 'full',

    [string]$DataDir = '',
    [string]$OutDir = '',
    [int]$Epochs = 20,
    [int]$BatchSize = 16,
    [double]$Lr = 3e-4,
    [string]$SelectBy = 'danger_csi',
    #: 默认就用 GPU：本机 torch（CPU 版）跑全量要 45 小时，而 RTX 5060 + cu128 只要几小时。
    #: 解释器由 Get-PythonPath 自动挑 CUDA 可用的那个（本机是 sd.webui 自带环境）。
    [ValidateSet('auto', 'cpu', 'cuda')]
    [string]$Device = 'cuda',

    #: 指定解释器。要用 GPU 必须指向带 CUDA 版 torch 的环境，本机是：
    #:   -Python "D:\sd.webui\system\python\python.exe"
    #: 留空则自动扫描（优先挑 CUDA 可用的）。用 scripts\check_env.py 查看候选。
    [string]$Python = '',

    [int]$MaxPerAirport = 0,

    [switch]$Resume,
    [switch]$SkipBound,
    [switch]$SkipCalib,
    [switch]$Check,
    [switch]$Help
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch {}
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'

function Write-Head([string]$T) {
    Write-Host ''
    Write-Host ('  ' + $T) -ForegroundColor Cyan
    Write-Host ('  ' + ('-' * 68)) -ForegroundColor DarkGray
}
function Write-Item([string]$K, [string]$V, [string]$C = 'Gray') {
    Write-Host ('  {0,-16}' -f $K) -NoNewline -ForegroundColor DarkGray
    Write-Host $V -ForegroundColor $C
}
function Write-Warn2([string]$T) { Write-Host ('  ! ' + $T) -ForegroundColor Yellow }
function Write-Bad([string]$T) { Write-Host ('  x ' + $T) -ForegroundColor Red }
function Write-Ok([string]$T) { Write-Host ('  v ' + $T) -ForegroundColor Green }

function Show-Usage {
    Write-Host ''
    Write-Host '  AIC 训练启动器 · 用法' -ForegroundColor White
    Write-Host '  ====================================================================' -ForegroundColor DarkGray
    @'
  最常用：
    .\train_full.bat                完整数据集，20 轮 → weights\full\
    .\train_full.bat -Check         只体检 + 测速 + 估算耗时，不训练
    .\train_full.bat -Resume        中断后接着训（进度存在 last.pth）

  参数：
  -Profile    full | subset       完整数据集(默认) / 抽样子集
  -DataDir    <路径>              覆盖数据目录（默认自动探测）
  -OutDir     <路径>              输出目录，默认 weights\full（不覆盖现有权重）
  -Epochs     20                  训练轮数
  -BatchSize  16                  批大小（CPU 16；8GB 显存可试 32~64）
  -Lr         3e-4                学习率
  -SelectBy   danger_csi          按哪个验证指标存最优权重
                                  danger_csi | f1_macro | accuracy
  -Device     cpu                 cpu | cuda | auto
  -MaxPerAirport 0                每机场最多用几个样本（0=全部，调试用）

  开关：
  -Resume        从 last.pth 续训
  -SkipCalib     跳过测速（省几十秒）
  -SkipBound     跳过 bounds 拟合（沿用已有文件）
  -Check         只演练不训练
  -Help          显示本帮助

  中断与续训：
    Ctrl+C 随时可停。训练脚本每轮覆盖写 last.pth（含模型/优化器/调度器/最优分数）。
    重新执行时加 -Resume 就从下一轮继续，已完成的轮次不会重跑。
    日志同时写入 weights\full\train-<时间戳>.log，另开终端可实时看：
      Get-Content weights\full\train-*.log -Wait -Tail 20

  训练完用新权重起看板（与旧权重对比）：
    .\dashboard.bat -Checkpoint weights\full\risk_best.pth -Bounds weights\full\bounds.json

  注意：
    · 完整数据集 train 75880 样本 / val 16260 样本，危险类 923 / 226 个
    · CPU 上每轮约 10 分钟（实测为准，启动时会自动测速）
    · 输出目录独立，不会覆盖 weights\risk_best.pth（那是子集模型）
'@ | ForEach-Object { Write-Host $_ -ForegroundColor Gray }
    Write-Host ''
}

function Get-PythonPath {
    # 优先用 -Python 指定的；否则扫描候选，**优先挑 CUDA 可用的**（本机是 sd.webui）。
    $cands = @()
    if ($Python) { $cands += $Python }
    if ($env:AIC_PYTHON) { $cands += $env:AIC_PYTHON }
    $cands += @(
        'D:\sd.webui\system\python\python.exe',
        'D:\Aimage\ComfyUI-aki-v3\python\python.exe',
        'python'
    )
    $c = Get-Command python -ErrorAction SilentlyContinue
    if ($c) { $cands += $c.Source }

    $fallback = $null
    foreach ($x in ($cands | Select-Object -Unique)) {
        if (-not $x) { continue }
        if ((Test-Path variable:x) -and -not $x) { continue }
        if ($x -match '[\\/]' -and -not (Test-Path $x)) { continue }
        try {
            $o = & $x -c "import sys,torch,numpy;print(sys.version.split()[0],torch.__version__,numpy.__version__,int(torch.cuda.is_available()))" 2>$null
            if ($LASTEXITCODE -eq 0 -and $o) {
                $p = ($o | Select-Object -First 1).Trim() -split '\s+'
                $info = @{ Exe = $x; Ver = $p[0]; Torch = $p[1]; Numpy = $p[2]; Cuda = ($p[3] -eq '1') }
                if ($info.Cuda) { return $info }      # 能上卡，直接用
                if (-not $fallback) { $fallback = $info }
            }
        } catch {}
    }
    return $fallback
}

function Test-DataDir([string]$P) { return ($P -and (Test-Path (Join-Path $P 'ZBAA_train.npy'))) }

function Find-FullData {
    $bases = @()
    if ($env:AIC_FULL_DATA) { $bases += $env:AIC_FULL_DATA }
    $bases += (Join-Path (Split-Path -Parent $Root) 'datasets--1yunyi--AeroWF')
    foreach ($b in $bases) {
        if (-not $b -or -not (Test-Path $b)) { continue }
        if (Test-DataDir $b) { return (Resolve-Path $b).Path }
        $p = Join-Path $b 'processed'
        if (Test-DataDir $p) { return (Resolve-Path $p).Path }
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

# ==================================================================== 体检

if ($Help) { Show-Usage; exit 0 }

Write-Host ''
Write-Host '  ====================================================================' -ForegroundColor DarkGray
Write-Host '   AIC · 完整数据集训练' -ForegroundColor White
Write-Host '  ====================================================================' -ForegroundColor DarkGray

Write-Head '环境'
$py = Get-PythonPath
if (-not $py) {
    Write-Bad '找不到带 torch 的 Python 解释器（本机 py 是 3.14，没有 torch；请用 python）'
    exit 1
}
Write-Item '解释器' "$($py.Exe)  ($($py.Ver))" 'Green'
Write-Item 'torch' "$($py.Torch)    numpy $($py.Numpy)"
Write-Item 'numpy兼容' $(if ([int]($py.Numpy -split '\.')[0] -lt 2) { 'numpy 1.x → 已启用 numpy._core 兼容层（能读 numpy 2.x 数据）' } else { 'numpy 2.x 原生支持' }) 'Green'
if ($py.Cuda) {
    Write-Item 'GPU' '可用' 'Green'
} else {
    Write-Item 'GPU' '不可用（这个解释器的 torch 是 +cpu 版）' 'Yellow'
}

$device = $Device
if ($device -eq 'cuda' -and -not $py.Cuda) {
    Write-Warn2 '指定了 -Device cuda，但当前 torch 用不了 GPU —— 改用 cpu。'
    Write-Host '    要上卡需重装 CUDA 版 torch，有改动现有环境的风险。' -ForegroundColor DarkGray
    $device = 'cpu'
}
if ($device -eq 'auto') { $device = if ($py.Cuda) { 'cuda' } else { 'cpu' } }

# ==================================================================== 数据

Write-Head '数据与输出'
if (-not $DataDir) {
    if ($Profile -eq 'full') {
        $found = Find-FullData
        if ($found) { $DataDir = $found }
        else {
            Write-Warn2 '没找到完整数据集，回退到 subset\finetune。可设环境变量 AIC_FULL_DATA 指定。'
            $Profile = 'subset'
        }
    }
    if (-not $DataDir) { $DataDir = 'subset\finetune' }
}
if (-not (Test-Path $DataDir)) { Write-Bad "数据目录不存在：$DataDir"; exit 1 }
$DataDir = (Resolve-Path $DataDir).Path

$npy = @(Get-ChildItem $DataDir -Filter '*_train.npy' -File -ErrorAction SilentlyContinue)
if ($npy.Count -eq 0) { Write-Bad "目录里没有 *_train.npy：$DataDir"; exit 1 }
$airports = ($npy | ForEach-Object { $_.Name.Split('_')[0] } | Sort-Object -Unique)

if (-not $OutDir) { $OutDir = if ($Profile -eq 'full') { 'weights\full' } else { 'weights\exp' } }
$OutAbs = Join-Path $Root $OutDir
New-Item -ItemType Directory -Force -Path $OutAbs | Out-Null

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$logFile = Join-Path $OutAbs "train-$stamp.log"
$boundFile = Join-Path $OutAbs 'bounds.json'
$lastCkpt = Join-Path $OutAbs 'last.pth'
$bestCkpt = Join-Path $OutAbs 'risk_best.pth'

Write-Item '数据目录' $DataDir
Write-Item '数据集' $(if ($Profile -eq 'full') { '完整数据集（连续 15 分钟滑窗）' } else { '抽样子集' }) $(if ($Profile -eq 'full') { 'Green' } else { 'Yellow' })
Write-Item '机场' ($airports -join ', ')
Write-Item '设备' $device $(if ($device -eq 'cuda') { 'Green' } else { 'Yellow' })
Write-Item '输出目录' $OutDir
Write-Item '日志' "train-$stamp.log"
Write-Item '轮数 / 批' "$Epochs 轮  ×  batch $BatchSize  ×  lr $Lr"
Write-Item '选点指标' $SelectBy $(if ($SelectBy -eq 'accuracy') { 'Yellow' } else { 'Gray' })

if (Test-Path $lastCkpt) {
    Write-Host ''
    Write-Item '已有续训点' $lastCkpt 'Green'
    if (-not $Resume) {
        Write-Warn2 '存在 last.pth 但没加 -Resume：会从头开始训练（旧续训点会被覆盖）。'
        Write-Host '    想接着上次跑：.\train_full.bat -Resume' -ForegroundColor DarkGray
    } else {
        Write-Ok '将从中断处继续。'
    }
}
if (Test-Path $bestCkpt) {
    Write-Warn2 "输出目录里已有 risk_best.pth —— 训练过程中被刷新最优权重时会覆盖它。"
}

# ==================================================================== ① 测速

if (-not $SkipCalib) {
    Write-Head '① 测速与耗时估算（不训练、不落盘）'
    & $py.Exe scripts\bench_train.py --data_dir $DataDir --steps 8 --batch_size $BatchSize `
        --epochs $Epochs --device $device --max_samples_per_airport $MaxPerAirport
    if ($LASTEXITCODE -ne 0) { Write-Bad '测速失败'; exit 1 }
} else {
    Write-Head '① 测速（已用 -SkipCalib 跳过）'
}

# ==================================================================== ② bounds

if (-not $SkipBound) {
    Write-Head '② 在训练集上拟合归一化 bounds'
    $boundArgs = @('scripts\fit_bounds.py', '--data_dir', $DataDir, '--out', $boundFile)
    & $py.Exe @boundArgs
    if ($LASTEXITCODE -ne 0) { Write-Bad 'bounds 拟合失败'; exit 1 }
} else {
    Write-Head '② bounds（已用 -SkipBound 跳过，沿用已有文件）'
}

# ==================================================================== ③ 训练

Write-Head '③ 正式训练'
$trainArgs = @(
    'scripts\train.py',
    '--data_dir', $DataDir,
    '--out_dir', $OutAbs,
    '--epochs', "$Epochs",
    '--batch_size', "$BatchSize",
    '--lr', "$Lr",
    '--device', $device,
    '--select_by', $SelectBy,
    '--save_every', '1',
    '--log_file', $logFile
)
if ($MaxPerAirport -gt 0) { $trainArgs += @('--max_samples_per_airport', "$MaxPerAirport") }
if ($Resume) { $trainArgs += '--resume' }

Write-Host ''
Write-Host ('  ' + ('python ' + ($trainArgs -join ' '))) -ForegroundColor DarkGray
Write-Host ''
Write-Host '  ────────────────────────────────────────────────────────────────' -ForegroundColor DarkGray
Write-Host '   Ctrl+C 可随时中断；进度已存进 last.pth，之后用 -Resume 接着跑。' -ForegroundColor DarkGray
Write-Host '   另开一个终端看实时日志：' -ForegroundColor DarkGray
Write-Host "     Get-Content '$logFile' -Wait -Tail 20" -ForegroundColor DarkGray
Write-Host '  ────────────────────────────────────────────────────────────────' -ForegroundColor DarkGray
Write-Host ''

if ($Check) {
    Write-Host '  -Check 指定：以上为演练，未真正开始训练。' -ForegroundColor Green
    Write-Host ''
    exit 0
}

$sw = [System.Diagnostics.Stopwatch]::StartNew()
& $py.Exe @trainArgs
$code = $LASTEXITCODE
$sw.Stop()

Write-Host ''
if ($code -ne 0) {
    Write-Bad "训练退出，代码 $code（耗时 $([math]::Round($sw.Elapsed.TotalMinutes,1)) 分钟）"
    Write-Host '  中断/失败都不会白费：加 -Resume 可以接着跑。' -ForegroundColor DarkGray
} else {
    Write-Ok "训练完成，总耗时 $([math]::Round($sw.Elapsed.TotalMinutes,1)) 分钟"
    Write-Host ''
    Write-Host '  产物：' -ForegroundColor White
    Write-Host "    $OutDir\risk_best.pth      最优权重（看板用这个）" -ForegroundColor Gray
    Write-Host "    $OutDir\bounds.json        归一化参数（必须与权重配套）" -ForegroundColor Gray
    Write-Host "    $OutDir\train_log.json     逐轮指标" -ForegroundColor Gray
    Write-Host "    $OutDir\train-$stamp.log   完整终端输出" -ForegroundColor Gray
    Write-Host ''
    Write-Host '  下一步：用新权重起看板（和旧权重对比着看）' -ForegroundColor White
    Write-Host "    .\dashboard.bat -Checkpoint $OutDir\risk_best.pth -Bounds $OutDir\bounds.json" -ForegroundColor Gray
}
Write-Host ''
if ($Host.Name -eq 'ConsoleHost' -and -not $env:AIC_NO_PAUSE) {
    Write-Host '  按回车键关闭…' -ForegroundColor DarkGray
    [void](Read-Host)
}
