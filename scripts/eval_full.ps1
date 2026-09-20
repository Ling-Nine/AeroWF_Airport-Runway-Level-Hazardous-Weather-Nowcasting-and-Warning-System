#requires -version 5.1
<#
.SYNOPSIS
    AIC AeroWF 一键测试集评估。

.DESCRIPTION
    复用 scripts\train.py 中已经跑通的数据集、collate 与评估函数，
    只做 test 集前向评估，不训练。默认使用 sd.webui 的 CUDA Python。

.PARAMETER Python
    Python 解释器。默认 D:\sd.webui\system\python\python.exe。
    如果你明确指定了 -Python，本脚本会原样使用，不会自动替换。

.PARAMETER Split
    train | val | test，默认 test。

.PARAMETER Checkpoint
    默认 weights\full\risk_best.pth。

.PARAMETER Bounds
    默认 weights\full\bounds.json。

.PARAMETER Device
    auto | cpu | cuda，默认 cuda。

.PARAMETER BatchSize
    推理批大小，默认 64。

.PARAMETER MaxPerAirport
    每机场最多评估多少样本，0 表示全部。

.PARAMETER Check
    只打印本次配置，不执行。
#>
[CmdletBinding()]
param(
    [string]$DataDir = '',
    [ValidateSet('train', 'val', 'test')]
    [string]$Split = 'test',
    [string]$Checkpoint = '',
    [string]$Bounds = '',
    [ValidateSet('auto', 'cpu', 'cuda')]
    [string]$Device = 'cuda',
    [int]$BatchSize = 64,
    [int]$MaxPerAirport = 0,
    [string]$Python = 'D:\sd.webui\system\python\python.exe',
    [switch]$Check,
    [switch]$Help
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Workspace = Split-Path -Parent $Root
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
function Write-Bad([string]$T) { Write-Host ('  x ' + $T) -ForegroundColor Red }
function Write-Ok([string]$T) { Write-Host ('  v ' + $T) -ForegroundColor Green }

if ($Help) {
    Write-Host ''
    Write-Host '  AIC 一键测试评估 · 用法' -ForegroundColor White
    Write-Host '  ====================================================================' -ForegroundColor DarkGray
    Write-Host '    .\eval_full.bat' -ForegroundColor Gray
    Write-Host '    .\eval_full.bat -Check' -ForegroundColor Gray
    Write-Host '    .\eval_full.bat -Split val -MaxPerAirport 50' -ForegroundColor Gray
    Write-Host '    .\eval_full.bat -Python "D:\Aimage\ComfyUI-aki-v3\python\python.exe"' -ForegroundColor Gray
    exit 0
}

function Find-DataDir([string]$DataDir) {
    if ($DataDir) {
        if (-not (Test-Path $DataDir)) { throw "数据目录不存在：$DataDir" }
        return (Resolve-Path $DataDir).Path
    }

    $base = Join-Path $Workspace 'datasets--1yunyi--AeroWF\snapshots'
    if (Test-Path $base) {
        $rev = Get-ChildItem $base -Directory | Sort-Object Name -Descending | Select-Object -First 1
        if ($rev) {
            $processed = Join-Path $rev.FullName 'processed'
            if (Test-Path (Join-Path $processed 'ZBAA_train.npy')) { return $processed }
        }
    }

    $subset = Join-Path $Root 'subset\finetune'
    if (Test-Path (Join-Path $subset 'ZBAA_train.npy')) { return $subset }
    throw '没有找到可用数据目录。请用 -DataDir 指定。'
}

$DataDir = Find-DataDir -DataDir $DataDir

if (-not $Checkpoint) {
    $Checkpoint = Join-Path $Root 'weights\full\risk_best.pth'
}
if (-not (Test-Path $Checkpoint)) { throw "权重不存在：$Checkpoint" }
$Checkpoint = (Resolve-Path $Checkpoint).Path

if (-not $Bounds) {
    $Bounds = Join-Path $Root 'weights\full\bounds.json'
}
if (-not (Test-Path $Bounds)) { throw "bounds 文件不存在：$Bounds" }
$Bounds = (Resolve-Path $Bounds).Path

if (-not $Python) {
    $Python = 'D:\sd.webui\system\python\python.exe'
}
if (-not (Test-Path $Python)) { throw "Python 解释器不存在：$Python" }
$Python = (Resolve-Path $Python).Path

$outDir = Join-Path $Root 'validation_results'
New-Item -ItemType Directory -Force $outDir | Out-Null
$outFile = Join-Path $outDir ("eval_" + $Split + ".json")

Write-Head 'AIC AeroWF 一键测试'
Write-Item '脚本' 'scripts\eval_test.py'
Write-Item '解释器' $Python 'Green'
Write-Item '数据目录' $DataDir 'Green'
Write-Item 'Split' $Split 'Green'
Write-Item '权重' $Checkpoint 'Green'
Write-Item 'bounds' $Bounds 'Green'
Write-Item '设备' $Device $(if ($Device -eq 'cuda') { 'Green' } else { 'Yellow' })
Write-Item '批大小' "$BatchSize"
Write-Item '结果文件' $outFile 'Cyan'

if ($Check) {
    Write-Host ''
    Write-Ok '-Check 指定：仅打印配置，未执行。'
    exit 0
}

$evalArgs = @(
    'scripts\eval_test.py',
    '--data_dir', $DataDir,
    '--split', $Split,
    '--checkpoint', $Checkpoint,
    '--bounds', $Bounds,
    '--out', $outFile,
    '--batch_size', "$BatchSize",
    '--device', $Device
)
if ($MaxPerAirport -gt 0) { $evalArgs += @('--max_samples_per_airport', "$MaxPerAirport") }

Write-Host ''
Write-Host ('  ' + $Python + ' ' + ($evalArgs -join ' ')) -ForegroundColor DarkGray
Write-Host ''

& $Python @evalArgs
$code = $LASTEXITCODE

Write-Host ''
if ($code -ne 0) {
    Write-Bad "评估退出，代码 $code"
} else {
    Write-Ok "评估完成，结果文件：$outFile"
    Write-Host ''
    Write-Host '  请把这个 JSON 文件路径发给 Codex 做结果对比。' -ForegroundColor DarkGray
}

exit $code