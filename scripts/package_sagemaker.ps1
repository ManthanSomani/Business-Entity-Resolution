$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)

$archive = Join-Path (Get-Location) 'sagemaker_v6_bundle.tar'
if (Test-Path $archive) {
    throw "Archive already exists: $archive. Move or rename it before packaging again."
}

tar -cf $archive `
  src `
  tests `
  scripts `
  requirements.txt `
  requirements-cloud.txt `
  reports/model_structure.json `
  README.md `
  EXPERIMENTS.md `
  data/test_source1.parquet `
  data/test_source2.parquet `
  data/test_source3.parquet `
  data/utils/validate_submission.py `
  cache/test_reference_token_frequency.parquet `
  runs/model_v6_l63/model.txt `
  runs/model_v6_l63/config.json `
  runs/model_v6_l63/decision.json `
  runs/model_v6_l63/decision_tuning.json

if ($LASTEXITCODE -ne 0) { throw 'tar packaging failed' }
Get-Item $archive | Select-Object FullName,Length,LastWriteTime
