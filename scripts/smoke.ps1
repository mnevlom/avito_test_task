[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location $repoRoot
try {
    function Invoke-Docker {
        param([Parameter(Mandatory)][string[]]$Arguments)
        $output = & docker @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "docker $($Arguments -join ' ') failed with exit code $LASTEXITCODE"
        }
        return $output
    }

    $composePath = Join-Path $repoRoot 'compose.yaml'
    if (-not (Test-Path -LiteralPath $composePath)) {
        throw 'compose.yaml is missing; Docker Compose runtime is not wired yet.'
    }

    $configJson = Invoke-Docker -Arguments @('compose', '-f', $composePath, '--profile', '*', 'config', '--format', 'json')
    $config = ($configJson -join "`n") | ConvertFrom-Json
    $agent = $config.services.rdagent
    $grader = $config.services.grader
    if ($null -eq $agent -or $null -eq $grader) {
        throw 'Compose must define rdagent and grader services.'
    }

    $agentMounts = @($agent.volumes)
    $agentMountText = ($agentMounts | ForEach-Object { "$($_.source) -> $($_.target)" }) -join "`n"
    if ($agentMountText -match '(?i)docker\.sock|data[/\\]raw|data[/\\]prepared[/\\]private|runs[/\\]grader|DS Bootcamp') {
        throw "rdagent has a forbidden mount:`n$agentMountText"
    }
    $bundleMount = @($agentMounts | Where-Object { $_.source -match '(?i)rdagent_bundle' })
    $agentRunMount = @($agentMounts | Where-Object { $_.source -match '(?i)runs[/\\]agent' })
    if ($agentMounts.Count -ne 2 -or $bundleMount.Count -ne 1 -or $agentRunMount.Count -ne 1) {
        throw "rdagent must have exactly the bundle and runs/agent mounts:`n$agentMountText"
    }
    if ($bundleMount[0].target -ne '/data/bundle' -or $bundleMount[0].read_only -ne $true -or
        $agentRunMount[0].target -ne '/workspace/runs' -or $agentRunMount[0].read_only -eq $true) {
        throw "rdagent bundle must be read-only and its own run mount writable:`n$agentMountText"
    }
    $graderMounts = @($grader.volumes)
    $graderMountText = ($graderMounts | ForEach-Object { "$($_.source) -> $($_.target)" }) -join "`n"
    $labelMount = @($graderMounts | Where-Object { $_.source -match '(?i)dev_labels\.parquet' })
    $graderRunMount = @($graderMounts | Where-Object { $_.source -match '(?i)runs[/\\]grader' })
    if ($graderMounts.Count -ne 2 -or $labelMount.Count -ne 1 -or $graderRunMount.Count -ne 1) {
        throw "grader must have exactly private labels and runs/grader mounts:`n$graderMountText"
    }
    if ($labelMount[0].read_only -ne $true -or $graderRunMount[0].read_only -eq $true) {
        throw "grader labels must be read-only and its run mount writable:`n$graderMountText"
    }
    if ($config.services.gpt2giga.image -ne 'ghcr.io/ai-forever/gpt2giga:0.3.1') {
        throw 'gpt2giga image must use the pinned 0.3.1 release.'
    }
    if ($agent.environment.AVITO_LABELS_PATH -or $agent.environment.AVITO_GRADER_RUN_ROOT) {
        throw 'rdagent must not receive private grader paths.'
    }
    if ($agent.environment.GPT2GIGA_ENABLE_API_KEY_AUTH -or $agent.environment.OPENAI_API_KEY) {
        throw 'rdagent must not receive the upstream Gpt2Giga key or an upstream OpenAI key.'
    }
    if ($config.services.gpt2giga.environment.GPT2GIGA_ENABLE_API_KEY_AUTH -ne 'True') {
        throw 'Gpt2Giga must require its local API key so the agent cannot bypass the accounting gateway.'
    }
    if ($agent.environment.CHAT_MODEL -notmatch '^openai/' -or
        $agent.environment.EMBEDDING_MODEL -ne 'openai/local-hypothesis-v1' -or
        $agent.environment.AVITO_LOCAL_EMBEDDINGS -ne 'true' -or
        $agent.environment.AVITO_PRE_REQUEST_RESERVE -ne 'true') {
        throw 'LiteLLM must route chat and local embeddings through the OpenAI-compatible accounting gateway.'
    }
    foreach ($limitName in @('AVITO_RUN_SECONDS', 'AVITO_TOKEN_BUDGET')) {
        $limitValue = [string]$agent.environment.$limitName
        if ($limitValue -and ($limitValue -notmatch '^\d+$' -or [long]$limitValue -le 0)) {
            throw "$limitName must be an empty optional value in smoke config or a positive integer."
        }
    }

    Invoke-Docker -Arguments @('compose', '-f', $composePath, '--profile', '*', 'build', 'project', 'grader', 'rdagent') | Out-Host
    $agentCmd = Invoke-Docker -Arguments @('image', 'inspect', $agent.image, '--format', '{{json .Config.Cmd}}')
    if (($agentCmd -join '') -notmatch 'avito_rank.agent_runner') {
        throw 'RD-Agent image default command must invoke the bounded runner.'
    }
    Invoke-Docker -Arguments @('compose', '-f', $composePath, '--profile', '*', 'pull', 'gpt2giga') | Out-Host
    Invoke-Docker -Arguments @('compose', '-f', $composePath, '--profile', '*', 'up', '-d', 'grader') | Out-Host
    try {
        $health = $null
        for ($attempt = 0; $attempt -lt 30; $attempt++) {
            try {
                $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 2
                break
            } catch {
                Start-Sleep -Seconds 1
            }
        }
        if ($null -eq $health -or $health.status -ne 'ok') {
            throw 'grader health endpoint did not return status=ok.'
        }

        Invoke-Docker -Arguments @('compose', '-f', $composePath, '--profile', '*', 'run', '--rm', '--no-deps', 'project', 'python', '-c', 'import avito_rank.grader_server, avito_rank.grader; print("project imports ok")') | Out-Host
        $scenarioInitCheck = 'from pathlib import Path; from unittest.mock import patch; from rdagent.app.data_science.conf import DS_RD_SETTING; from rdagent.scenarios.data_science.scen import DataScienceScen, get_ds_env; from rdagent.scenarios.shared.get_runtime_info import check_runtime_environment; root=Path(DS_RD_SETTING.local_data_path); sample_path=root/"sample"/"avito-ranking"; assert DS_RD_SETTING.sample_data_by_LLM is True, "DS_SAMPLE_DATA_BY_LLM must be true for read-only bundle initialization"; env=get_ds_env(); assert env.conf.enable_cache is False, "ENABLE_CACHE must be false to avoid stale runtime checks"; check_runtime_environment(env); patch.object(DataScienceScen,"_analysis_competition_description",lambda self: setattr(self,"metric_direction_guess",True)).start(); scenario=DataScienceScen("avito-ranking"); assert Path(scenario.debug_path)==root/"avito-ranking"; assert Path(scenario.debug_path).is_dir(); assert not sample_path.exists(); print("runtime environment and DataScienceScen initialized without writing a sample path")'
        Invoke-Docker -Arguments @('compose', '-f', $composePath, '--profile', '*', 'run', '--rm', '--no-deps', 'rdagent', 'python', '-c', $scenarioInitCheck) | Out-Host
        $agentCheck = 'from pathlib import Path; import runpy; import shutil; import subprocess; from rdagent.scenarios.data_science.scen import DataScienceScen; from rdagent.oai.llm_conf import LLM_SETTINGS; assert LLM_SETTINGS.chat_stream is False, "CHAT_STREAM must disable streaming"; subprocess.run(["conda","--version"],check=True); subprocess.run(["conda","create","-y","-p","/tmp/conda-smoke","python=3.11"],check=True,stdout=subprocess.DEVNULL); subprocess.run(["conda","run","-p","/tmp/conda-smoke","python","--version"],check=True); subprocess.run(["conda","env","remove","-y","-p","/tmp/conda-smoke"],check=True,stdout=subprocess.DEVNULL); subprocess.run(["rdagent","--help"],check=True,stdout=subprocess.DEVNULL); subprocess.run(["rdagent","data_science","--competition","avito-ranking","--loop-n","1","--help"],check=True,stdout=subprocess.DEVNULL); sample=Path("/data/bundle/avito-ranking/sample_submission.csv"); shutil.copyfile(sample, "submission.csv"); runpy.run_path("/data/bundle/eval/avito-ranking/valid.py", run_name="__main__"); print("conda, rdagent CLI/imports, non-streaming setting and valid.py CLI validation ok")'
        Invoke-Docker -Arguments @('compose', '-f', $composePath, '--profile', '*', 'run', '--rm', '--no-deps', 'rdagent', 'python', '-c', $agentCheck) | Out-Host
        Invoke-Docker -Arguments @('compose', '-f', $composePath, '--profile', '*', 'run', '--rm', '--no-deps', 'rdagent', 'python', '/workspace/bounded_smoke.py') | Out-Host
        Write-Host 'Smoke passed: Compose mounts, images, imports, public valid.py, and grader health.'
    } finally {
        Invoke-Docker -Arguments @('compose', '-f', $composePath, '--profile', '*', 'down') | Out-Host
    }
} finally {
    Pop-Location
}
