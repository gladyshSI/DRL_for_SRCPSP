<# Upload/install the isolated scratch B files. Does not submit cluster jobs. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$ClusterTarget,
    [ValidateRange(1, 65535)][int]$Port = 22
)
$ErrorActionPreference = 'Stop'
$projectRoot = (Get-Item -LiteralPath $PSScriptRoot).Parent.Parent.FullName
$archive = Join-Path $projectRoot 'data/structured_rl/large_scale_scratch_b/transfers/scratch_b_seed0_addon.zip'
$expected = ((Get-Content -LiteralPath ($archive + '.sha256') -Raw).Trim() -split '\s+')[0]
$actual = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ine $expected) { throw 'Local scratch B bundle checksum differs.' }
$stage = '/projects/rcpspst/SRL_models/.scratch-b-install-' + [guid]::NewGuid().ToString('N')
function Invoke-ScratchBInstall {
    param([string]$Script)
    $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Script.Replace("`r", '')))
    & ssh.exe -p $Port -o ServerAliveInterval=30 -o ServerAliveCountMax=6 `
        $ClusterTarget "printf '%s' '$encoded' | base64 -d | bash"
    if ($LASTEXITCODE -ne 0) { throw "Remote scratch B installation failed: exit $LASTEXITCODE" }
}
Invoke-ScratchBInstall "set -euo pipefail`nmkdir -- '$stage'"
& scp.exe -P $Port -o ServerAliveInterval=30 -o ServerAliveCountMax=6 $archive "${ClusterTarget}:${stage}/scratch_b.zip"
if ($LASTEXITCODE -ne 0) { throw 'Scratch B bundle upload failed.' }
$script = @'
set -euo pipefail
root=/projects/rcpspst/SRL_models
stage='__STAGE__'
cd "$stage"
printf '%s  scratch_b.zip\n' '__SHA__' | sha256sum -c -
mkdir payload
unzip -q scratch_b.zip -d payload
cd "$root"
export PYTHONDONTWRITEBYTECODE=1
singularity exec --bind "$root:$root" \
    /apps/containerCollections/CUDA12/pytorch-NGC-25-01.sif \
    "$root/venv/bin/python" "$stage/payload/srl/install_large_scale_scratch_b_bundle.py" \
    --root "$root" --bundle-root "$stage/payload"
bash -n srl/cluster/large_scale_scratch_b.sh
bash -n srl/cluster/submit_large_scale_scratch_b.sh
echo 'Installed scratch B runner. No jobs submitted. See md_files/large_scale_scratch_b.md for smoke and production commands.'
'@
Invoke-ScratchBInstall ($script.Replace('__STAGE__', $stage).Replace('__SHA__', $actual))
