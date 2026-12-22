param(
    [Parameter(Mandatory = $true)]
    [string]$ShardDirectory,
    [switch]$AssembleAndValidate
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$runRoot = Join-Path $root "runs/model_v6_l63/test_batches"
$stage = Join-Path $root "cloud_shard_staging"
$resolvedShards = (Resolve-Path -LiteralPath $ShardDirectory).Path
$archives = @(Get-ChildItem -LiteralPath $resolvedShards -Filter "cloud_shard_batches_*.tar*" -File)

if ($archives.Count -eq 0) {
    throw "No cloud_shard_batches_*.tar or .tar.gz archives found in $resolvedShards"
}

Write-Output "Found $($archives.Count) shard archives:"
$archives | Sort-Object Name | ForEach-Object { Write-Output "  $($_.Name) ($($_.Length) bytes)" }

if (Test-Path -LiteralPath $stage) {
    Remove-Item -LiteralPath $stage -Recurse -Force
}
New-Item -ItemType Directory -Path $stage | Out-Null

foreach ($archive in $archives) {
    Write-Output "Extracting $($archive.Name)"
    & tar -xzf $archive.FullName -C $stage
    if ($LASTEXITCODE -ne 0) {
        throw "tar failed for $($archive.FullName)"
    }
}

$stagedBatchRoot = Join-Path $stage "runs/model_v6_l63/test_batches"
if (-not (Test-Path -LiteralPath $stagedBatchRoot)) {
    throw "The archives do not contain runs/model_v6_l63/test_batches"
}

$copied = 0
$skipped = 0
foreach ($sourceBatch in Get-ChildItem -LiteralPath $stagedBatchRoot -Directory | Sort-Object Name) {
    if ($sourceBatch.Name -notmatch '^\d{5}$') {
        throw "Unexpected directory in shard: $($sourceBatch.FullName)"
    }
    $index = [int]$sourceBatch.Name
    if ($index -lt 0 -or $index -ge 87) {
        throw "Out-of-range batch directory: $($sourceBatch.Name)"
    }
    foreach ($required in @("accepted.parquet", "candidate_pairs.tsv", "complete.json")) {
        if (-not (Test-Path -LiteralPath (Join-Path $sourceBatch.FullName $required))) {
            throw "Incomplete cloud batch $($sourceBatch.Name): missing $required"
        }
    }

    $destinationBatch = Join-Path $runRoot $sourceBatch.Name
    if (Test-Path -LiteralPath (Join-Path $destinationBatch "complete.json")) {
        $skipped++
        continue
    }
    New-Item -ItemType Directory -Path $destinationBatch -Force | Out-Null
    foreach ($required in @("accepted.parquet", "candidate_pairs.tsv", "complete.json")) {
        Copy-Item -LiteralPath (Join-Path $sourceBatch.FullName $required) `
            -Destination (Join-Path $destinationBatch $required) -Force
    }
    $copied++
}

$missing = @()
for ($index = 0; $index -lt 87; $index++) {
    $complete = Join-Path $runRoot ("{0:D5}/complete.json" -f $index)
    if (-not (Test-Path -LiteralPath $complete)) {
        $missing += ($index + 1)
    }
}

Write-Output "Cloud batches copied: $copied"
Write-Output "Already-complete local batches skipped: $skipped"
if ($missing.Count -gt 0) {
    throw "Integration is incomplete. Missing 1-based batches: $($missing -join ', ')"
}
Write-Output "Coverage check passed: all 87 batches are complete."

if (-not $AssembleAndValidate) {
    Write-Output "Integration complete. Re-run with -AssembleAndValidate to build and validate final outputs."
    exit 0
}

$python = Join-Path $root ".venv/Scripts/python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment not found: $python"
}

$env:PYTHONPATH = Join-Path $root "src"
$env:ER_DUCKDB_MEMORY = "4GB"
$env:ER_DUCKDB_THREADS = "4"

Push-Location $root
try {
    & $python -m er.predict --run model_v6_l63 --batch-size 20000 --assemble-only
    if ($LASTEXITCODE -ne 0) { throw "Final assembly failed" }

    & $python -m er.audit --output output/model_v6_l63
    if ($LASTEXITCODE -ne 0) { throw "Disk-backed audit failed" }

    & $python data/utils/validate_submission.py `
        --matching output/model_v6_l63/matching_results.tsv `
        --candidate output/model_v6_l63/candidate_pairs.tsv `
        --test-dir data/dataset/test `
        --check-ids
    if ($LASTEXITCODE -ne 0) { throw "Organizer validator failed" }

    $expectedLines = 1732545
    $matchingLines = (Get-Content -LiteralPath "output/model_v6_l63/matching_results.tsv" -ReadCount 10000 | ForEach-Object { $_.Count } | Measure-Object -Sum).Sum
    $candidateLines = (Get-Content -LiteralPath "output/model_v6_l63/candidate_pairs.tsv" -ReadCount 10000 | ForEach-Object { $_.Count } | Measure-Object -Sum).Sum
    if ($matchingLines -ne $expectedLines -or $candidateLines -ne $expectedLines) {
        throw "Unexpected line counts. matching=$matchingLines candidate=$candidateLines expected=$expectedLines"
    }

    Write-Output "FINAL OUTPUTS PASSED BOTH VALIDATORS"
    Get-Item "output/model_v6_l63/matching_results.tsv", "output/model_v6_l63/candidate_pairs.tsv", "output/model_v6_l63/audit.json", "output/model_v6_l63/provenance.json" |
        Select-Object Name, Length, LastWriteTime
    Get-FileHash "output/model_v6_l63/matching_results.tsv", "output/model_v6_l63/candidate_pairs.tsv" -Algorithm SHA256
}
finally {
    Pop-Location
}
