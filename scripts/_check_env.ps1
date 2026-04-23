$cred = Join-Path $env:USERPROFILE '.kaggle\kaggle.json'
if (Test-Path $cred) { Write-Host 'KAGGLE_CREDS: FOUND' }
else { Write-Host 'KAGGLE_CREDS: NOT_FOUND' }
try {
  pip show kaggle 2>&1 | Select-String '^Name|^Version'
} catch {
  Write-Host 'kaggle pip package not installed'
}
