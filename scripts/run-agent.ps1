[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location $repoRoot
try {
    $config = & docker compose --profile agent --profile live config --format json | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) {
        throw 'Docker Compose configuration could not be resolved.'
    }
    foreach ($limitName in @('AVITO_RUN_SECONDS', 'AVITO_TOKEN_BUDGET')) {
        $limitValue = [string]$config.services.rdagent.environment.$limitName
        if ($limitValue -notmatch '^\d+$' -or [long]$limitValue -le 0) {
            throw "Set $limitName to a positive integer in .env before starting a live run."
        }
    }
    & docker compose --profile agent --profile live build rdagent
    if ($LASTEXITCODE -ne 0) {
        throw "RD-Agent image build failed with exit code $LASTEXITCODE"
    }
    & docker compose --profile agent --profile live run --rm rdagent
    if ($LASTEXITCODE -ne 0) {
        throw "Bounded RD-Agent run failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}
