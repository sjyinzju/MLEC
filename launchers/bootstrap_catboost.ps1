param(
    [ValidateSet('A','B','CHECK','SMOKE')][string]$Action = 'CHECK',
    [string]$Python = '',
    [string]$DataRoot = '',
    [string]$OutputRoot = '',
    [string]$RouteA = '',
    [string]$RunId = '',
    [int]$CpuWorkers = 4
)
$ErrorActionPreference = 'Stop'
$taskRepo = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $taskRepo
try {
    $taskCheck = "import sys,struct; assert sys.version_info[:2]==(3,11) and struct.calcsize('P')==8, '64-bit Python 3.11 required'"
    if (-not $Python) { $Python = $env:MLEC_PYTHON }
    if (-not $Python) {
        $Python = Join-Path $taskRepo '.venv-catboost\Scripts\python.exe'
        if (-not (Test-Path -LiteralPath $Python)) {
            $taskBase = ''
            foreach ($taskPy in (Get-Command py.exe, python.exe -CommandType Application -All -ErrorAction SilentlyContinue)) {
                $taskPrefix = @()
                if ($taskPy.Name -eq 'py.exe') { $taskPrefix = @('-3.11') }
                try { & $taskPy.Source @taskPrefix -c $taskCheck *> $null }
                catch { continue }
                if ($LASTEXITCODE -eq 0) { $taskBase = $taskPy.Source; break }
            }
            if (-not $taskBase) { throw 'Install 64-bit Python 3.11 or set MLEC_PYTHON to its executable.' }
            & $taskBase @taskPrefix -m venv (Join-Path $taskRepo '.venv-catboost')
            if ($LASTEXITCODE -ne 0) { throw 'Unable to create the CatBoost virtual environment.' }
        }
    }
    & $Python -c $taskCheck
    if ($LASTEXITCODE -ne 0) { throw 'The selected interpreter must be 64-bit Python 3.11.' }
    $taskCheckDeps = "from scripts.market_state.experiments.runtime import environment; environment('catboost')"
    $taskLock = 'requirements-python311-lock.txt'
    if (-not (Test-Path -LiteralPath $taskLock)) { $taskLock = 'launchers/catboost/requirements-python311-lock.txt' }
    $taskProbe = @'
import sys
try:
    from scripts.market_state.experiments.runtime import environment
    environment('catboost')
except Exception:
    sys.exit(1)
'@
    & $Python -c $taskProbe
    if ($LASTEXITCODE -ne 0) {
        if (Test-Path 'wheels\catboost-*-win_amd64.whl') {
            & $Python -m pip install --disable-pip-version-check --no-index --find-links wheels -r requirements-catboost.txt -c $taskLock
        } else {
            & $Python -m pip install --disable-pip-version-check -r requirements-catboost.txt -c $taskLock
        }
        if ($LASTEXITCODE -ne 0) { throw 'Installing the locked CatBoost environment failed.' }
    }
    & $Python -c $taskCheckDeps
    if ($LASTEXITCODE -ne 0) { throw 'CatBoost dependency versions do not match the lock.' }
    if (Test-Path -LiteralPath 'package.manifest.json') {
        & $Python -m scripts.market_state.experiments.portable --verify .
        if ($LASTEXITCODE -ne 0) { throw 'CatBoost portable package file verification failed.' }
    }
    $taskArgs = @('-m','scripts.market_state.experiments.catboost_run')
    if ($Action -eq 'CHECK') { $taskArgs += @('preflight','--route','A') }
    elseif ($Action -eq 'SMOKE') { $taskArgs += @('technical','--portable-smoke','--execute') }
    else { $taskArgs += @('pipeline','--route',$Action,'--resume','--execute') }
    if ($DataRoot) { $taskArgs += @('--data-root',$DataRoot) }
    if ($OutputRoot) { $taskArgs += @('--output-root',$OutputRoot) }
    if ($RouteA) { $taskArgs += @('--route-a',$RouteA) }
    if ($RunId) { $taskArgs += @('--run-id',$RunId) }
    $taskArgs += @('--cpu-workers',"$CpuWorkers")
    & $Python @taskArgs
    if ($LASTEXITCODE -ne 0) { throw 'CatBoost command stopped. Keep its output directory for resume.' }
} finally { Pop-Location }
