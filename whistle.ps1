$ErrorActionPreference = "Stop"

$ProjectRoot = $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Receipt = Join-Path $ProjectRoot "installation.json"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    Write-Error "whistle: virtual environment not found: $Python"
    exit 1
}

& $Python -m whistle run --receipt $Receipt --hotkey "<ctrl>+<space>" --mode hold @args
exit $LASTEXITCODE
