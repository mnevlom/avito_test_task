[CmdletBinding()]
param(
    [long]$RunSeconds,
    [long]$TokenBudget,
    [long]$LoopCount,
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$previousRunSeconds = [Environment]::GetEnvironmentVariable('AVITO_RUN_SECONDS')
$previousTokenBudget = [Environment]::GetEnvironmentVariable('AVITO_TOKEN_BUDGET')
$previousLocalKey = [Environment]::GetEnvironmentVariable('GPT2GIGA_API_KEY')
$previousRunDir = [Environment]::GetEnvironmentVariable('AVITO_AGENT_HOST_RUN_DIR')

Push-Location $repoRoot
try {
    if ($PSBoundParameters.ContainsKey('RunSeconds')) {
        $env:AVITO_RUN_SECONDS = [string]$RunSeconds
    }
    if ($PSBoundParameters.ContainsKey('TokenBudget')) {
        $env:AVITO_TOKEN_BUDGET = [string]$TokenBudget
    }
    if ($PSBoundParameters.ContainsKey('LoopCount') -and $LoopCount -le 0) {
        throw 'LoopCount must be a positive integer.'
    }
    $agentCommand = @('python', '-m', 'avito_rank.agent_runner', '--',
        'rdagent', 'data_science', '--competition', 'avito-ranking')
    if ($PSBoundParameters.ContainsKey('LoopCount')) {
        $agentCommand += @('--loop-n', [string]$LoopCount)
    }
    # This key protects the local Gpt2Giga service. The provider credential is
    # supplied separately and is never written to a repository file.
    $env:GPT2GIGA_API_KEY = [Convert]::ToHexString(
        [System.Security.Cryptography.RandomNumberGenerator]::GetBytes(32)
    )

    $runId = "$(Get-Date -Format 'yyyyMMdd-HHmmss')-$([guid]::NewGuid().ToString('N').Substring(0, 8))"
    $runDir = Join-Path $repoRoot "runs/agent/$runId"
    $env:AVITO_AGENT_HOST_RUN_DIR = $runDir

    $config = & docker compose --profile agent --profile live config --format json | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) {
        throw 'Docker Compose configuration could not be resolved.'
    }
    foreach ($limitName in @('AVITO_RUN_SECONDS', 'AVITO_TOKEN_BUDGET')) {
        $limitValue = [string]$config.services.rdagent.environment.$limitName
        if ($limitValue -notmatch '^\d+$' -or [long]$limitValue -le 0) {
            throw "Set $limitName to a positive integer before starting a live run."
        }
    }
    if ([string]::IsNullOrWhiteSpace([string]$config.services.gpt2giga.environment.GIGACHAT_CREDENTIALS)) {
        throw 'Set GIGACHAT_CREDENTIALS before starting a live run.'
    }
    foreach ($requiredPath in @(
        'data/prepared/rdagent_bundle/avito-ranking/train/train.csv',
        'data/prepared/rdagent_bundle/avito-ranking/test/test.csv',
        'data/prepared/rdagent_bundle/avito-ranking/sample_submission.csv',
        'data/prepared/private/dev_labels.parquet'
    )) {
        if (-not (Test-Path -LiteralPath (Join-Path $repoRoot $requiredPath))) {
            throw "Required prepared input is missing: $requiredPath"
        }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $repoRoot 'data/prepared/manifest.json'))) {
        throw 'Required prepared input is missing: data/prepared/manifest.json'
    }
    & docker info --format '{{.OSType}}' | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw 'Docker Desktop is unavailable.'
    }
    if ($CheckOnly) {
        Write-Host "Preflight passed for $($config.services.rdagent.environment.AVITO_RUN_SECONDS) seconds and $($config.services.rdagent.environment.AVITO_TOKEN_BUDGET) tokens. No services started."
        return
    }

    New-Item -ItemType Directory -Force -Path $runDir | Out-Null
    $consoleLog = Join-Path $runDir 'console.log'
    $gitCommit = (& git rev-parse HEAD).Trim()
    $manifestHash = (Get-FileHash -LiteralPath (Join-Path $repoRoot 'data/prepared/manifest.json') -Algorithm SHA256).Hash
    [ordered]@{
        run_id = $runId
        started_at = (Get-Date).ToUniversalTime().ToString('o')
        source_commit = $gitCommit
        data_manifest_sha256 = $manifestHash
        wall_time_limit_seconds = [long]$config.services.rdagent.environment.AVITO_RUN_SECONDS
        token_limit = [long]$config.services.rdagent.environment.AVITO_TOKEN_BUDGET
        max_request_bytes = [long]$config.services.rdagent.environment.AVITO_MAX_REQUEST_BYTES
        max_completion_tokens = [long]$config.services.rdagent.environment.AVITO_MAX_COMPLETION_TOKENS
        pre_request_reserve = [string]$config.services.rdagent.environment.AVITO_PRE_REQUEST_RESERVE
        chat_model = [string]$config.services.rdagent.environment.CHAT_MODEL
        embedding_model = [string]$config.services.rdagent.environment.EMBEDDING_MODEL
        agent_command = ($agentCommand -join ' ')
    } | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath (Join-Path $runDir 'launch.json') -Encoding utf8

    $imageBuilt = $false
    $servicesStarted = $false
    $agentExitCode = $null
    try {
        & docker compose --profile agent --profile live build rdagent 2>&1 |
            Tee-Object -FilePath $consoleLog -Append
        if ($LASTEXITCODE -ne 0) {
            throw "RD-Agent image build failed with exit code $LASTEXITCODE"
        }
        $imageBuilt = $true

        $servicesStarted = $true
        & docker compose --profile agent --profile live up -d --wait --wait-timeout 180 --force-recreate gpt2giga grader 2>&1 |
            Tee-Object -FilePath $consoleLog -Append
        if ($LASTEXITCODE -ne 0) {
            throw "Supporting services failed to start with exit code $LASTEXITCODE"
        }
        & docker compose --profile agent --profile live run --rm --no-deps rdagent @agentCommand 2>&1 |
            Tee-Object -FilePath $consoleLog -Append
        $agentExitCode = $LASTEXITCODE
    } finally {
        if ($imageBuilt) {
            & docker run --rm --mount "type=bind,source=$runDir,target=/workspace/runs" -w /workspace/runs avito-rank-rdagent:task5 `
                python -m avito_rank.export_agent_run --run-root /workspace/runs --output /workspace/runs/summary 2>&1 |
                Tee-Object -FilePath $consoleLog -Append
            if ($LASTEXITCODE -ne 0) {
                Write-Warning "Artifact export failed with exit code $LASTEXITCODE; raw RD-Agent logs remain in $runDir"
            }
        }
        if ($servicesStarted) {
            & docker compose --profile agent --profile live rm -f -s gpt2giga grader 2>&1 |
                Tee-Object -FilePath $consoleLog -Append
            if ($LASTEXITCODE -ne 0) {
                Write-Warning 'Could not remove supporting services; inspect them with docker compose ps.'
            }
        }
        Write-Host "Run artifacts: $runDir"
    }
    if ($agentExitCode -ne 0) {
        throw "Bounded RD-Agent run failed with exit code $agentExitCode; inspect $consoleLog"
    }
} finally {
    [Environment]::SetEnvironmentVariable('AVITO_RUN_SECONDS', $previousRunSeconds)
    [Environment]::SetEnvironmentVariable('AVITO_TOKEN_BUDGET', $previousTokenBudget)
    [Environment]::SetEnvironmentVariable('GPT2GIGA_API_KEY', $previousLocalKey)
    [Environment]::SetEnvironmentVariable('AVITO_AGENT_HOST_RUN_DIR', $previousRunDir)
    Pop-Location
}
