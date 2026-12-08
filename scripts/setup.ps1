[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$SourceDir,
    [string]$OutputDir = (Join-Path (Split-Path $PSScriptRoot -Parent) 'data/prepared')
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$sourcePath = (Resolve-Path -LiteralPath $SourceDir).Path
$outputPath = [System.IO.Path]::GetFullPath($OutputDir)
foreach ($required in @('train.csv.gz', 'test.csv.gz', 'sample_submission.csv')) {
    if (-not (Test-Path -LiteralPath (Join-Path $sourcePath $required) -PathType Leaf)) {
        throw "Source folder must contain ${required}: $sourcePath"
    }
}
if (Test-Path -LiteralPath $outputPath) {
    if (@(Get-ChildItem -LiteralPath $outputPath -Force).Count -gt 0) {
        throw "Output directory must be empty: $outputPath"
    }
} else {
    New-Item -ItemType Directory -Path $outputPath -Force | Out-Null
}

Push-Location $repoRoot
try {
    & docker build -t avito-rank-project:task6 .
    if ($LASTEXITCODE -ne 0) { throw "Docker image build failed with exit code $LASTEXITCODE" }

    $script = 'from pathlib import Path; import shutil; from avito_rank.data import prepare_data; from avito_rank.agent_bundle import build_agent_bundle; source=Path("/input"); output=Path("/output"); prepare_data(source, output); build_agent_bundle(output, output/"rdagent_bundle"); shutil.copy2(source/"sample_submission.csv", output/"sample_submission.csv"); print("Prepared Parquet data, manifest and public RD-Agent bundle")'
    & docker run --rm --mount "type=bind,source=$sourcePath,target=/input,readonly" --mount "type=bind,source=$outputPath,target=/output" avito-rank-project:task6 python -c $script
    if ($LASTEXITCODE -ne 0) { throw "Docker data setup failed with exit code $LASTEXITCODE" }
    Write-Host "Prepared data and public bundle at $outputPath"
} finally {
    Pop-Location
}
