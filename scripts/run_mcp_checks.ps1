param([ValidateSet('all','vision','manifest','t10','t11-t14','t11','t12','t13','t14','t15-t18','t15','t16','t17','t18')][string]$Scope='all')
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path -Parent $PSScriptRoot
$UvPath=Join-Path $ProjectRoot 'work\mcp-tooling\bin\uv.exe'
$env:UV_CACHE_DIR=Join-Path $ProjectRoot 'work\uv-cache'
$env:UV_PYTHON_INSTALL_DIR=Join-Path $ProjectRoot 'work\uv-python'
$env:TEMP=Join-Path $ProjectRoot 'work\mcp-temp'
$env:TMP=$env:TEMP
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONIOENCODING='utf-8'
$env:RS_MCP_RUN_PROTOCOL='1'
$LogDirectory=Join-Path $ProjectRoot 'reports\mcp-t06-t09-20261128\checks'
New-Item -ItemType Directory -Force $LogDirectory | Out-Null
$TestsDirectory=Join-Path $ProjectRoot 'tests\mcp'
$Checks=@(
    @{Group='vision';Service='mci_road';Patterns=@('test_service_contract.py','test_mci_backend.py','test_semantic_contract.py','test_validation_semantic.py','test_stdio_protocol.py')},
    @{Group='vision';Service='changeformer_dsifn';Patterns=@('test_changeformer_dsifn.py')},
    @{Group='vision';Service='mambascd_second';Patterns=@('test_mambascd_second.py')},
    @{Group='vision';Service='forest_change';Patterns=@('test_forest_change.py')},
    @{Group='manifest';Service='dynamicworld_transition';Patterns=@('test_dynamicworld_transition.py')},
    @{Group='manifest';Service='sccd_monitor';Patterns=@('test_sccd_monitor.py')},
    @{Group='manifest';Service='sar_flood';Patterns=@('test_sar_flood.py')},
    @{Group='manifest';Service='burn_change';Patterns=@('test_dnbr.py')},
    @{Group='t10';Service='bbunet';Patterns=@('test_bbunet.py')},
    @{Group='t11-t14';Task='t11';Service='changeos';Patterns=@('test_changeos.py')},
    @{Group='t11-t14';Task='t12';Service='sar_change';Patterns=@('test_sar_change.py')},
    @{Group='t11-t14';Task='t13';Service='irg_mcs';Patterns=@('test_irg_mcs.py')},
    @{Group='t11-t14';Task='t14';Service='fc_siam_diff';Patterns=@('test_fc_siam_diff.py')},
    @{Group='t15-t18';Task='t15';Service='hyperspectral_cva';Patterns=@('test_hyperspectral_cva.py')},
    @{Group='t15-t18';Task='t16';Service='cold_monitor';Patterns=@('test_cold_monitor.py')},
    @{Group='t15-t18';Task='t17';Service='m3c2';Patterns=@('test_m3c2.py')},
    @{Group='t15-t18';Task='t18';Service='anychange';Patterns=@('test_anychange.py')}
)
foreach($Check in $Checks){
    if($Scope -ne 'all' -and $Check.Group -ne $Scope -and $Check.Task -ne $Scope){continue}
    foreach($Pattern in $Check.Patterns){
        if($Check.Group -eq 't10'){
            $LogDirectory=Join-Path $ProjectRoot 'reports\mcp-t10-20261128\checks'
            New-Item -ItemType Directory -Force $LogDirectory | Out-Null
        }
        elseif($Check.Group -eq 't11-t14'){
            $LogDirectory=Join-Path $ProjectRoot ('reports\mcp-t11-t14-20261129\'+$Check.Task+'\checks')
            New-Item -ItemType Directory -Force $LogDirectory | Out-Null
        }
        elseif($Check.Group -eq 't15-t18'){
            $LogDirectory=Join-Path $ProjectRoot ('reports\mcp-t15-t18-20261129\'+$Check.Task+'\checks')
            New-Item -ItemType Directory -Force $LogDirectory | Out-Null
        }
        $LogPath=Join-Path $LogDirectory ($Pattern+'.log')
        $ServiceDirectory=Join-Path $ProjectRoot ('mcp_services\'+$Check.Service)
        Write-Output ('Checking '+$Check.Service+' / '+$Pattern)
        & $UvPath --directory $ServiceDirectory run --frozen --no-sync python -B -m unittest discover -s $TestsDirectory -p $Pattern -v *> $LogPath
        $CheckExit=$LASTEXITCODE
        if($CheckExit -ne 0){Get-Content -LiteralPath $LogPath -Tail 35;throw ('Checks failed: '+$Pattern)}
        Get-Content -LiteralPath $LogPath -Tail 4
    }
}
Write-Output 'Selected checks passed in their corresponding isolated environments.'
