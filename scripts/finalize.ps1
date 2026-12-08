[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$TemplatePath,
    [Parameter(Mandatory)][string]$PredictionsPath,
    [Parameter(Mandatory)][string]$OutputPath,
    [string]$PackOutputPath
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$template = (Resolve-Path -LiteralPath $TemplatePath).Path
$predictions = (Resolve-Path -LiteralPath $PredictionsPath).Path
$output = [System.IO.Path]::GetFullPath($OutputPath)
$outputDirectory = Split-Path -Parent $output
if (-not (Test-Path -LiteralPath $outputDirectory)) {
    New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
}
if (Test-Path -LiteralPath $output) { throw "Refusing to overwrite submission: $output" }

$arguments = @(
    '--template', "/input/template/$([System.IO.Path]::GetFileName($template))",
    '--predictions', "/input/predictions/$([System.IO.Path]::GetFileName($predictions))",
    '--output', "/output/$([System.IO.Path]::GetFileName($output))"
)
$mounts = @(
    '--mount', "type=bind,source=$(Split-Path -Parent $template),target=/input/template,readonly",
    '--mount', "type=bind,source=$(Split-Path -Parent $predictions),target=/input/predictions,readonly",
    '--mount', "type=bind,source=$outputDirectory,target=/output"
)
if ($PackOutputPath) {
    $packOutput = [System.IO.Path]::GetFullPath($PackOutputPath)
    if ((Split-Path -Parent $packOutput) -ne $outputDirectory) {
        throw 'PackOutputPath must be in the same directory as OutputPath.'
    }
    if (Test-Path -LiteralPath $packOutput) { throw "Refusing to overwrite packed output: $packOutput" }
    $arguments += @('--pack-output', "/output/$([System.IO.Path]::GetFileName($packOutput))")
}

Push-Location $repoRoot
try {
    & docker build -t avito-rank-project:task6 .
    if ($LASTEXITCODE -ne 0) { throw "Docker image build failed with exit code $LASTEXITCODE" }
    & docker run --rm @mounts avito-rank-project:task6 python -m avito_rank.finalize @arguments
    if ($LASTEXITCODE -ne 0) { throw "Docker finalization failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
