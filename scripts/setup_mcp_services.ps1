param(
    [ValidateSet('all', 'tinycd', 'mci_road', 'changeformer_dsifn', 'mambascd_second', 'forest_change', 'dynamicworld_transition', 'sccd_monitor', 'sar_flood', 'burn_change', 'bbunet', 'changeos', 'sar_change', 'irg_mcs', 'fc_siam_diff', 'hyperspectral_cva', 'cold_monitor', 'm3c2', 'anychange')][string]$Service = 'all',
    [string]$BootstrapPython = 'python',
    [string]$Python = '3.11'
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$UvPath = Join-Path $ProjectRoot 'work\mcp-tooling\bin\uv.exe'
$TaskTemp = Join-Path $ProjectRoot 'work\mcp-temp'
New-Item -ItemType Directory -Force $TaskTemp | Out-Null
$env:UV_CACHE_DIR = Join-Path $ProjectRoot 'work\uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $ProjectRoot 'work\uv-python'
$env:UV_LINK_MODE = 'hardlink'
$env:PIP_CACHE_DIR = Join-Path $ProjectRoot 'work\pip-cache'
$env:TEMP = $TaskTemp
$env:TMP = $TaskTemp
$env:PYTHONDONTWRITEBYTECODE = '1'

if (-not (Test-Path -LiteralPath $UvPath)) {
    & $BootstrapPython -m pip install 'uv==0.13.10' --target (Join-Path $ProjectRoot 'work\mcp-tooling') -i 'https://pypi.tuna.tsinghua.edu.cn/simple' --disable-pip-version-check
    if ($LASTEXITCODE -ne 0) { throw 'uv installation failed' }
}
# A path to an existing Python 3.11 is also accepted. uv venvs never inherit its packages.
$Services = if ($Service -eq 'all') { @('tinycd', 'mci_road', 'changeformer_dsifn', 'mambascd_second', 'forest_change', 'dynamicworld_transition', 'sccd_monitor', 'sar_flood', 'burn_change', 'bbunet', 'changeos', 'sar_change', 'irg_mcs', 'fc_siam_diff', 'hyperspectral_cva', 'cold_monitor', 'm3c2', 'anychange') } else { @($Service) }
foreach ($Name in $Services) {
    & $UvPath sync --directory (Join-Path $ProjectRoot "mcp_services\$Name") --frozen --python $Python
    if ($LASTEXITCODE -ne 0) { throw "$Name environment setup failed" }
}

# Centralize by same-volume hard links, preserving the original locations.
$Weights = @(
    @{ Source = 'algorithms\tinycd\pretrained_models\levir_best.pth'; Target = 'RS-Weight\tinycd\levir_best.pth' },
    @{ Source = 'Multi_change\models_ckpt\MCI_model.pth'; Target = 'RS-Weight\mci\MCI_model.pth' }
)
foreach ($Weight in $Weights) {
    $SourcePath = Join-Path $ProjectRoot $Weight.Source
    $TargetPath = Join-Path $ProjectRoot $Weight.Target
    if ((Test-Path -LiteralPath $SourcePath) -and -not (Test-Path -LiteralPath $TargetPath)) {
        New-Item -ItemType Directory -Force (Split-Path -Parent $TargetPath) | Out-Null
        try { New-Item -ItemType HardLink -Path $TargetPath -Target $SourcePath | Out-Null }
        catch { Write-Warning "Cannot make hard link; service can still use original weight: $SourcePath" }
    }
}
New-Item -ItemType Directory -Force (Join-Path $ProjectRoot 'RS-Dataset') | Out-Null
Write-Host 'Python environments ready. Neural tools require pinned weights; T13 requires MATLAB/toolboxes/MEX, T17 requires the official CloudCompare/M3C2 portable runtime. See docs/mcp-services.md.'
