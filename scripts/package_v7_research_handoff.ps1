param(
    [string]$Output = "v7_research_handoff.zip"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$stage = Join-Path $root "v7_research_handoff"
$archive = Join-Path $root $Output

if (Test-Path -LiteralPath $stage) {
    Remove-Item -LiteralPath $stage -Recurse -Force
}
New-Item -ItemType Directory -Path $stage | Out-Null

$rootFiles = @(
    ".gitignore",
    "requirements.txt",
    "requirements-cloud.txt",
    "METHODOLOGY.md",
    "README.md",
    "EXPERIMENTS.md",
    "SAGEMAKER.md",
    "V7_HANDOFF.md",
    "V7_RESEARCH_PROMPT.md",
    "V7_BUNDLE_MANIFEST.md"
)
foreach ($relative in $rootFiles) {
    Copy-Item -LiteralPath (Join-Path $root $relative) -Destination (Join-Path $stage $relative)
}

foreach ($directory in @("src", "tests", "scripts", "reports", "licenses")) {
    Copy-Item -LiteralPath (Join-Path $root $directory) -Destination (Join-Path $stage $directory) -Recurse
}

New-Item -ItemType Directory -Path (Join-Path $stage "data") | Out-Null
foreach ($relative in @("data/README.md", "data/Documentation_template.md", "data/prepared_all.json", "data/utils/validate_submission.py")) {
    $destination = Join-Path $stage $relative
    New-Item -ItemType Directory -Path (Split-Path -Parent $destination) -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $root $relative) -Destination $destination
}

$runNames = @("baseline_v1", "baseline_v2", "baseline_v3", "baseline_v4", "model_v5_100k", "model_v6_l63")
foreach ($runName in $runNames) {
    $sourceRun = Join-Path $root "runs/$runName"
    if (-not (Test-Path -LiteralPath $sourceRun)) { continue }
    $destinationRun = Join-Path $stage "runs/$runName"
    New-Item -ItemType Directory -Path $destinationRun -Force | Out-Null
    foreach ($sourceFile in Get-ChildItem -LiteralPath $sourceRun -File) {
        if ($sourceFile.Extension -notin @(".json", ".tsv", ".txt", ".md")) { continue }
        Copy-Item -LiteralPath $sourceFile.FullName -Destination (Join-Path $destinationRun $sourceFile.Name)
    }
}

Get-ChildItem -LiteralPath $stage -Recurse -Directory -Force |
    Where-Object { $_.Name -eq "__pycache__" } |
    Sort-Object FullName -Descending |
    Remove-Item -Recurse -Force
Get-ChildItem -LiteralPath $stage -Recurse -File -Force |
    Where-Object { $_.Extension -eq ".pyc" } |
    Remove-Item -Force

$inventoryPath = Join-Path $stage "INVENTORY.txt"
$inventory = Get-ChildItem -LiteralPath $stage -Recurse -File |
    Sort-Object FullName |
    ForEach-Object {
        $relative = $_.FullName.Substring($stage.Length + 1).Replace("\", "/")
        $hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        "{0}`t{1}`t{2}" -f $relative, $_.Length, $hash
    }
@("relative_path`tsize_bytes`tsha256") + $inventory |
    Set-Content -LiteralPath $inventoryPath -Encoding UTF8

if (Test-Path -LiteralPath $archive) {
    Remove-Item -LiteralPath $archive -Force
}
Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $archive -CompressionLevel Optimal

$archiveHash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Output "Created: $archive"
Write-Output "Bytes: $((Get-Item -LiteralPath $archive).Length)"
Write-Output "SHA256: $archiveHash"
