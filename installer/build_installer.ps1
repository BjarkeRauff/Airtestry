<#
.SYNOPSIS
    Stages a self-contained offline Python + PyTorch CUDA runtime for Airtestry
    and compiles AirtestrySetup.exe using Inno Setup 6 (ISCC.exe).

.EXAMPLE
    .\installer\build_installer.ps1
    .\installer\build_installer.ps1 -IncludeTrellis
#>
param(
    [switch]$IncludeTrellis,
    [switch]$SkipCompile
)

$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$StageDir = Join-Path $PSScriptRoot "stage"
$DistDir = Join-Path $PSScriptRoot "dist"
$VenvDir = Join-Path $Root ".venv"

if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
    throw "Expected virtual environment at $VenvDir. Create and populate .venv first."
}

# Locate base Python installation used by .venv
$BasePythonDir = & (Join-Path $VenvDir "Scripts\python.exe") -c "import sys; print(sys.base_prefix)"
$BasePythonDir = $BasePythonDir.Trim()
if (-not (Test-Path (Join-Path $BasePythonDir "pythonw.exe"))) {
    throw "Could not find pythonw.exe in base Python directory: $BasePythonDir"
}

Write-Host "==> Cleaning staging directory: $StageDir" -ForegroundColor Cyan
if (Test-Path $StageDir) {
    Remove-Item -LiteralPath $StageDir -Recurse -Force
}
New-Item -ItemType Directory -Path $StageDir | Out-Null
New-Item -ItemType Directory -Path $DistDir -Force | Out-Null

# 1. Copy Airtestry source & entry point
Write-Host "==> Copying Airtestry application source..." -ForegroundColor Cyan
Copy-Item -LiteralPath (Join-Path $Root "main.py") -Destination $StageDir
Copy-Item -LiteralPath (Join-Path $Root "README.md") -Destination $StageDir
Copy-Item -LiteralPath (Join-Path $Root "pyproject.toml") -Destination $StageDir
Copy-Item -LiteralPath (Join-Path $Root "requirements.txt") -Destination $StageDir

& robocopy (Join-Path $Root "airtestry") (Join-Path $StageDir "airtestry") /E /XD __pycache__ .git /XF *.pyc *.pyo /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -gt 7) { throw "robocopy airtestry failed with code $LASTEXITCODE" }

# 2. Copy lightweight assets & models folder READMEs (no heavy downloaded weights)
Write-Host "==> Copying assets & model folder structure..." -ForegroundColor Cyan
New-Item -ItemType Directory -Path (Join-Path $StageDir "assets\hdris") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $StageDir "assets\preview_meshes") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $StageDir "assets\characters") -Force | Out-Null
if (Test-Path (Join-Path $Root "assets\hdris\README.md")) {
    Copy-Item (Join-Path $Root "assets\hdris\README.md") (Join-Path $StageDir "assets\hdris\README.md")
}
if (Test-Path (Join-Path $Root "assets\preview_meshes\README.md")) {
    Copy-Item (Join-Path $Root "assets\preview_meshes\README.md") (Join-Path $StageDir "assets\preview_meshes\README.md")
}
if (Test-Path (Join-Path $Root "assets\characters\manny.npz")) {
    Copy-Item (Join-Path $Root "assets\characters\manny.npz") (Join-Path $StageDir "assets\characters\manny.npz")
}

foreach ($cat in @("_imagediffusion", "_imageupscale", "_videogen", "_geometry", "_animation", "_mocap")) {
    $dstCat = Join-Path $StageDir "models\$cat"
    New-Item -ItemType Directory -Path $dstCat -Force | Out-Null
    $srcReadme = Join-Path $Root "models\$cat\README.md"
    if (Test-Path $srcReadme) {
        Copy-Item $srcReadme (Join-Path $dstCat "README.md")
    }
}

# 3. Build self-contained relocatable Python runtime (base Python + .venv site-packages)
Write-Host "==> Staging self-contained Python runtime from $BasePythonDir + .venv..." -ForegroundColor Cyan
$StagePy = Join-Path $StageDir "python"
& robocopy $BasePythonDir $StagePy /E /XD __pycache__ Doc tcl test tests idlelib Scripts site-packages /XF *.pyc *.pyo /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -gt 7) { throw "robocopy base python failed with code $LASTEXITCODE" }

& robocopy (Join-Path $VenvDir "Lib\site-packages") (Join-Path $StagePy "Lib\site-packages") /E /XD __pycache__ /XF *.pyc *.pyo /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -gt 7) { throw "robocopy site-packages failed with code $LASTEXITCODE" }

# Optional: include isolated TRELLIS.2 worker environment
if ($IncludeTrellis -and (Test-Path (Join-Path $Root ".venv_trellis2"))) {
    Write-Host "==> Staging optional .venv_trellis2 worker..." -ForegroundColor Cyan
    & robocopy (Join-Path $Root ".venv_trellis2") (Join-Path $StageDir ".venv_trellis2") /E /XD __pycache__ /XF *.pyc *.pyo /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -gt 7) { throw "robocopy .venv_trellis2 failed with code $LASTEXITCODE" }
}

# 4. Create console-log launcher batch file
$BatContent = @"
@echo off
cd /d "%~dp0"
"%~dp0python\python.exe" "%~dp0main.py" %*
if errorlevel 1 pause
"@
Set-Content -LiteralPath (Join-Path $StageDir "LaunchAirtestry.bat") -Value $BatContent -Encoding ASCII

Write-Host "==> Staging complete: $StageDir" -ForegroundColor Green

if ($SkipCompile) {
    Write-Host "SkipCompile specified. Run Inno Setup on installer\Airtestry.iss to compile." -ForegroundColor Yellow
    exit 0
}

# 5. Compile Inno Setup installer
$IsccCandidates = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles}\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
)
$Iscc = $IsccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Iscc) {
    $cmd = Get-Command iscc.exe -ErrorAction SilentlyContinue
    if ($cmd) { $Iscc = $cmd.Source }
}

if (-not $Iscc) {
    Write-Host ""
    Write-Host "Inno Setup 6 (ISCC.exe) was not found." -ForegroundColor Yellow
    Write-Host "1. Download & install Inno Setup 6 from: https://jrsoftware.org/isdl.php" -ForegroundColor Yellow
    Write-Host "2. Re-run: .\installer\build_installer.ps1" -ForegroundColor Yellow
    exit 0
}

Write-Host "==> Compiling AirtestrySetup.exe with $Iscc ..." -ForegroundColor Cyan
& $Iscc (Join-Path $PSScriptRoot "Airtestry.iss")
if ($LASTEXITCODE -ne 0) {
    throw "ISCC.exe exited with code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Installer built successfully in: $DistDir" -ForegroundColor Green
Get-ChildItem $DistDir | Format-Table Name, @{Name="Size (MB)"; Expression={[math]::Round($_.Length / 1MB, 1)}}
