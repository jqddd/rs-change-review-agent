param([string]$Python = '3.11')
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$UvPath = Join-Path $ProjectRoot 'work/mcp-tooling/bin/uv.exe'
if (-not (Test-Path -LiteralPath $UvPath)) { throw 'Run scripts/setup_mcp_services.ps1 first to install project uv and algorithm environments.' }
$env:UV_CACHE_DIR = Join-Path $ProjectRoot 'work/uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $ProjectRoot 'work/uv-python'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $UvPath sync --directory (Join-Path $ProjectRoot 'agent_runtime') --frozen --python $Python
if ($LASTEXITCODE -ne 0) { throw 'Agent runtime setup failed' }
Write-Host 'Agent runtime ready. Run agent_runtime/.venv/Scripts/python.exe scripts/run_mcp_agent.py --list-tools'
