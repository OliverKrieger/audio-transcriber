# scripts/UvSyncGuard.ps1
# Dot-source this file from run.ps1, then call: InvokeUvSyncGuard -ProjectRoot <path>

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function GetFileSha256 {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path
    )

    if (!(Test-Path -LiteralPath $Path)) {
        return $null
    }

    return (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash
}

function InvokeUvSyncGuard {
    param(
        [Parameter(Mandatory = $true)]
        [string]$ProjectRoot
    )

    $uvLock = Join-Path $ProjectRoot "uv.lock"
    $pyproject = Join-Path $ProjectRoot "pyproject.toml"
    $cacheDir = Join-Path $ProjectRoot ".cache"
    $stampFile = Join-Path $cacheDir "uv-project.sha256"

    if (!(Test-Path -LiteralPath $uvLock)) {
        Write-Host "No uv.lock found at $uvLock. Skipping uv sync."
        return
    }

    if (!(Test-Path -LiteralPath $cacheDir)) {
        New-Item -ItemType Directory -Path $cacheDir | Out-Null
    }

    $lockHash = GetFileSha256 -Path $uvLock
    $projectHash = GetFileSha256 -Path $pyproject
    $currentHash = "$lockHash|$projectHash"
    $previousHash = if (Test-Path -LiteralPath $stampFile) {
        (Get-Content -LiteralPath $stampFile -Raw).Trim()
    }
    else {
        ""
    }

    if ([string]::IsNullOrWhiteSpace($previousHash) -or $previousHash -ne $currentHash) {
        Write-Host "uv.lock/pyproject.toml changed (or first run). Running: uv sync"
        & uv sync
        if ($LASTEXITCODE -ne 0) {
            throw "uv sync failed with exit code $LASTEXITCODE"
        }

        Set-Content -LiteralPath $stampFile -Value $currentHash -Encoding ASCII
        Write-Host "uv sync complete. Updated stamp: $stampFile"
    }
    else {
        Write-Host "uv.lock unchanged. Skipping uv sync."
    }
}
