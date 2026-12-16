<# Upload/install the new combined-report files only. Does not submit jobs. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$ClusterTarget,
    [ValidateRange(1, 65535)][int]$Port = 22
)
$ErrorActionPreference = 'Stop'
$projectRoot = (Get-Item -LiteralPath $PSScriptRoot).Parent.Parent.FullName
$archive = Join-Path $projectRoot 'data/structured_rl/combined_research_report/transfers/combined_research_report_addon.zip'
$expected = ((Get-Content -LiteralPath ($archive + '.sha256') -Raw).Trim() -split '\s+')[0]
$actual = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ine $expected) { throw 'Local report bundle checksum differs.' }
$stage = '/projects/rcpspst/SRL_models/.combined-report-install-' + [guid]::NewGuid().ToString('N')
function Invoke-ReportInstall {
    param([string]$Script)
    $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Script.Replace("`r", '')))
    & ssh.exe -p $Port -o ServerAliveInterval=30 -o ServerAliveCountMax=6 `
        $ClusterTarget "printf '%s' '$encoded' | base64 -d | bash"
    if ($LASTEXITCODE -ne 0) { throw "Remote report installation failed: exit $LASTEXITCODE" }
}
Invoke-ReportInstall "set -euo pipefail`nmkdir -- '$stage'"
& scp.exe -P $Port -o ServerAliveInterval=30 -o ServerAliveCountMax=6 $archive "${ClusterTarget}:${stage}/report.zip"
if ($LASTEXITCODE -ne 0) { throw 'Report bundle upload failed.' }
$script = @'
set -euo pipefail
root=/projects/rcpspst/SRL_models
stage='__STAGE__'
cd "$stage"
printf '%s  report.zip\n' '__SHA__' | sha256sum -c -
mkdir payload
unzip -q report.zip -d payload
cd "$root"
export PYTHONDONTWRITEBYTECODE=1
singularity exec --bind "$root:$root" \
    /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
    "$root/venv/bin/python" "$stage/payload/srl/install_combined_research_report_bundle.py" \
    --root "$root" --bundle-root "$stage/payload"
bash -n srl/cluster/combined_research_report.sh
echo 'Installed report generator. No jobs submitted. See md_files/combined_research_report.md for readiness and final report commands.'
'@
Invoke-ReportInstall ($script.Replace('__STAGE__', $stage).Replace('__SHA__', $actual))
