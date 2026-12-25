<#
.SYNOPSIS
  MeguvizCAC v1.5.2 One-Click Continual Post-Training & Active-Mining Pipeline (Master DuckDB 2.0 SSOT, Local RTX 4060 Ti).

.EXAMPLE
  .\meguviz_cac\run_v151_oneclick.ps1 -BaseReleaseDir "C:\path\to\v150_r1_eval" -Version "v1.5.2-w1" -CommitWatermark -RunMiner
#>
param(
    [Parameter(Mandatory=$true)]
    [string]$BaseReleaseDir,
    [string]$Version = "v1.5.2-w1",
    [ValidateSet("fast", "major")]
    [string]$Mode = "fast",
    [string]$OutRoot = "d:\DevArea\MeguvizModel\scratch\v152_runs",
    [string]$MasterDb = "d:\DevArea\MeguvizModel\master-db\meguviz_unified_corpus.duckdb",
    [string]$WatermarkPath = "d:\DevArea\MeguvizModel\master-db\v152_watermark_state.json",
    [string]$OjinjinDir = "C:\Users\Administrator\.gemini\antigravity\brain\242df01f-00da-4879-a473-77ff33f0867a\scratch\OjinjinBench",
    [string]$ShowdownScript = "C:\Users\Administrator\.gemini\antigravity\brain\242df01f-00da-4879-a473-77ff33f0867a\scratch\bench_v150_full_showdown.py",
    [int]$MaxMasterDbT0 = 250000,
    [int]$PostSteps = 2000,
    [int]$QatSteps = 400,
    [int]$BatchSize = 64,
    [switch]$CommitWatermark,
    [switch]$RunMiner,
    [switch]$SmokeTest
)

$ErrorActionPreference = "Stop"
$RepoRoot = "d:\DevArea\MeguvizModel"
$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$RunDir = Join-Path $OutRoot $Version
$IngestDir = Join-Path $RunDir "stream_ingest"
$ReleaseDir = Join-Path $RunDir "release"
$MineDir = Join-Path $RunDir "active_mine"
New-Item -ItemType Directory -Force -Path $IngestDir, $ReleaseDir | Out-Null

Write-Host "=== [v1.5.2 One-Click] Version=$Version Mode=$Mode MasterDB=$MasterDb Base=$BaseReleaseDir ===" -ForegroundColor Cyan

# Stage 1: Master DuckDB 2.0 SSOT Streaming Watermark Ingestion + 3-Layer Zero-Leakage + T3_QUARANTINE Firewall
$IngestArgs = @(
    "-u", "-m", "meguviz_cac.v151_stream_ingestor",
    "--delta-dir", (Join-Path $RepoRoot "v123-sibling-delta"),
    "--master-db", $MasterDb,
    "--max-master-db-t0", "$MaxMasterDbT0",
    "--sibling-dir", (Join-Path $RepoRoot "v122-sibling-datafactory"),
    "--gold-v2-dir", (Join-Path $RepoRoot "v12-gold-refinery-datafactory"),
    "--wave3-dir", (Join-Path $RepoRoot "v12-gold-refinery-datafactory"),
    "--v11-data-dir", (Join-Path $RepoRoot "v11-omniguard-datafactory"),
    "--base-release-dir", $BaseReleaseDir,
    "--watermark", $WatermarkPath,
    "--out", $IngestDir
)
if (Test-Path $OjinjinDir) { $IngestArgs += @("--ojinjin-dir", $OjinjinDir) }
if ($CommitWatermark) { $IngestArgs += "--commit-watermark" }
if ($SmokeTest) { $IngestArgs += "--smoke-test" }

Write-Host "`n[Stage 1/4] Running v151_stream_ingestor (Master DuckDB 2.0 SSOT)..." -ForegroundColor Yellow
& $Py @IngestArgs
if ($LASTEXITCODE -ne 0) { throw "Stage 1 (v151_stream_ingestor) failed with code $LASTEXITCODE" }

# Stage 2: Anti-Forgetting Continual Post-Training + Fixed 14-Pt WiSE-FT + 1:1 T3/T4 + Disjoint Cal + QAT + 17/17 CI
$PostArgs = @(
    "-u", "-m", "meguviz_cac.posttrain_v151_heaven_loop",
    "--base-release-dir", $BaseReleaseDir,
    "--stream-pack", (Join-Path $IngestDir "v151_stream_pack.jsonl.gz"),
    "--sibling-dir", (Join-Path $RepoRoot "v122-sibling-datafactory"),
    "--gold-v2-dir", (Join-Path $RepoRoot "v12-gold-refinery-datafactory"),
    "--wave3-dir", (Join-Path $RepoRoot "v12-gold-refinery-datafactory"),
    "--v11-data-dir", (Join-Path $RepoRoot "v11-omniguard-datafactory"),
    "--out", $ReleaseDir,
    "--version", $Version,
    "--mode", $Mode,
    "--post-steps", "$PostSteps",
    "--qat-steps", "$QatSteps",
    "--batch-size", "$BatchSize"
)
if ($SmokeTest) { $PostArgs += "--smoke-test" }

Write-Host "`n[Stage 2/4] Running posttrain_v151_heaven_loop..." -ForegroundColor Yellow
& $Py @PostArgs
if ($LASTEXITCODE -ne 0) { throw "Stage 2 (posttrain_v151_heaven_loop) failed with code $LASTEXITCODE" }

# Stage 3: Zero-Leakage Blind Showdown Evaluation
if (Test-Path $ShowdownScript) {
    $ShowdownOut = Join-Path $RunDir "showdown-$Version.json"
    $ShowArgs = @($ShowdownScript, "--release-dir", $ReleaseDir, "--out", $ShowdownOut)
    if ($SmokeTest) { $ShowArgs += "--quick-smoke" }
    Write-Host "`n[Stage 3/4] Running bench_v150_full_showdown..." -ForegroundColor Yellow
    & $Py @ShowArgs
    if ($LASTEXITCODE -ne 0) { throw "Stage 3 (bench_v150_full_showdown) failed with code $LASTEXITCODE" }
}

# Optional Stage 4: Native 4-Signal Active-Learning Mining on Live Master DuckDB 2.0
if ($RunMiner) {
    $MineArgs = @(
        "-u", "-m", "meguviz_cac.mine_v151_active_frontier",
        "--release-dir", $ReleaseDir,
        "--master-db", $MasterDb,
        "--exclude-watermark", $WatermarkPath,
        "--out", $MineDir
    )
    if ($SmokeTest) { $MineArgs += "--smoke-test" }
    Write-Host "`n[Stage 4/4] Running mine_v151_active_frontier (Master DuckDB 2.0)..." -ForegroundColor Yellow
    & $Py @MineArgs
    if ($LASTEXITCODE -ne 0) { throw "Stage 4 (mine_v151_active_frontier) failed with code $LASTEXITCODE" }
}

Write-Host "`n=== [DONE] v1.5.2 Release Ready: $ReleaseDir ===" -ForegroundColor Green
