param(
    [Parameter(Mandatory=$true)][string]$RepoUrl,
    [Parameter(Mandatory=$true)][string]$AppUrl,
    [Parameter(Mandatory=$true)][string]$VideoUrl
)

$base = Split-Path -Parent $PSScriptRoot
$py = Join-Path $base ".venv\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "generate_poster.py"

Write-Host "Regenerando PDF del poster con los enlaces publicos definitivos..." -ForegroundColor Cyan
& $py $script --repo $RepoUrl --app $AppUrl --video $VideoUrl
Write-Host "Listo. El PDF actualizado se guardo en poster\ y en la carpeta raiz de ACA 1." -ForegroundColor Green
