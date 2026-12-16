<#
Install the smoke-report fix only. -Smoke also starts a fresh detached smoke test.
Never submits production training or CPLEX solves.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$ClusterTarget,
    [ValidateRange(1, 65535)][int]$Port = 22,
    [switch]$Smoke
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Get-Item -LiteralPath $PSScriptRoot).Parent.Parent.FullName
$remoteRoot = '/projects/rcpspst/SRL_models'
$patchId = [guid]::NewGuid().ToString('N')
$remoteStage = "$remoteRoot/.scratch-smoke-report-fix-$patchId"
$archivePath = Join-Path ([IO.Path]::GetTempPath()) "scratch-smoke-report-fix-$patchId.zip"

function Invoke-PatchClusterBash {
    param([Parameter(Mandatory = $true)][string]$Script)
    $encoded = [Convert]::ToBase64String(
        [Text.Encoding]::UTF8.GetBytes($Script.Replace("`r", ''))
    )
    & ssh.exe -p $Port -o ServerAliveInterval=30 -o ServerAliveCountMax=6 `
        $ClusterTarget "printf '%s' '$encoded' | base64 -d | bash"
    if ($LASTEXITCODE -ne 0) { throw "Remote patch command failed: exit $LASTEXITCODE" }
}

$files = @('srl/large_scale_scratch/reporting.py', 'srl/large_scale_scratch/__main__.py')
$hashes = [ordered]@{}
foreach ($file in $files) {
    $hashes[$file] = (Get-FileHash -LiteralPath (Join-Path $projectRoot $file) -Algorithm SHA256).Hash.ToLowerInvariant()
}
$manifest = @{ format = 'scratch-smoke-report-fix-v1'; files = $hashes } | ConvertTo-Json -Depth 4
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::Open($archivePath, [IO.Compression.ZipArchiveMode]::Create)
try {
    foreach ($file in ($files + @('srl/install_scratch_smoke_report_patch.py'))) {
        [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $zip, (Join-Path $projectRoot $file), $file
        ) | Out-Null
    }
    $entry = $zip.CreateEntry('scratch_smoke_report_patch.json')
    $writer = [IO.StreamWriter]::new($entry.Open(), [Text.UTF8Encoding]::new($false))
    try { $writer.Write($manifest) } finally { $writer.Dispose() }
} finally { $zip.Dispose() }
$checksum = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()

Invoke-PatchClusterBash "set -euo pipefail`nmkdir -- '$remoteStage'"
& scp.exe -P $Port -o ServerAliveInterval=30 -o ServerAliveCountMax=6 `
    $archivePath "${ClusterTarget}:${remoteStage}/patch.zip"
if ($LASTEXITCODE -ne 0) { throw "Patch upload failed: exit $LASTEXITCODE" }

$remoteScript = @'
set -euo pipefail
root=/projects/rcpspst/SRL_models
stage='__STAGE__'
cd "$stage"
printf '%s  patch.zip\n' '__SHA__' | sha256sum -c -
mkdir payload
unzip -q patch.zip -d payload
cd "$root"

# The failed smoke is finished. Avoid replacing code used by another scratch job.
job_names=$(squeue -h -u "$USER" -o '%j')
if printf '%s\n' "$job_names" | grep -qx 'scratch_D_seed0'; then
    echo 'A scratch job is pending/running; let it finish before patching.' >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cluster_python() {
    singularity exec --bind "$root:$root" \
        /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
        "$root/venv/bin/python" "$@"
}
cluster_python "$stage/payload/srl/install_scratch_smoke_report_patch.py" \
    --root "$root" --bundle-root "$stage/payload"
cluster_python -m srl.large_scale_scratch --stage preflight --execute > "$stage/preflight.json"
printf '\nPatch installed. Original files are retained in the printed backup directory.\n'
printf 'Preflight passed; details: %s/preflight.json\n' "$stage"
if [[ '__SMOKE__' == 'yes' ]]; then
    log="$stage/scratch_smoke.log"
    nohup bash srl/cluster/submit_large_scale_scratch.sh --smoke \
        > "$log" 2>&1 < /dev/null &
    printf 'Smoke helper PID: %s\nSmoke helper log: %s\n' "$!" "$log"
    echo 'The smoke is running in the background; inspect its result before production submission.'
fi
'@
$smokeValue = if ($Smoke) { 'yes' } else { 'no' }
Invoke-PatchClusterBash ($remoteScript.Replace('__STAGE__', $remoteStage).Replace('__SHA__', $checksum).Replace('__SMOKE__', $smokeValue))
Write-Output "Local patch archive retained: $archivePath"
