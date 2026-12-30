param(
    [string]$Image = "bolt-enterprise-ci:local"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Shards = @("tests", "checks")
$Stamp = [Guid]::NewGuid().ToString("N").Substring(0, 8)
$Containers = [ordered]@{}

Write-Host "==> Building Docker CI image ($Image)..."
docker build -t $Image -f (Join-Path $PSScriptRoot "ci.Dockerfile") $PSScriptRoot
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

try {
    foreach ($shard in $Shards) {
        $name = "bolt-ci-$shard-$Stamp"
        Write-Host "==> Starting shard '$shard' ($name)..."
        docker run -d `
            --name $name `
            -v "${RepoRoot}:/src:ro" `
            -v "bolt-ci-cargo-registry:/usr/local/cargo/registry" `
            -v "bolt-ci-cargo-git:/usr/local/cargo/git" `
            -v "bolt-ci-target-${shard}:/target" `
            -e "CARGO_TARGET_DIR=/target" `
            $Image `
            bash /src/scripts/ci-shard.sh $shard | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to start container for shard '$shard'."
        }
        $Containers[$shard] = $name
    }

    Write-Host "==> Waiting for $($Shards.Count) parallel shards..."
    $ExitCodes = [ordered]@{}
    $Failed = $false

    foreach ($shard in $Shards) {
        $name = $Containers[$shard]
        $code = (docker wait $name).Trim()
        $ExitCodes[$shard] = [int]$code
        if ([int]$code -ne 0) {
            $Failed = $true
        }
    }

    foreach ($shard in $Shards) {
        $name = $Containers[$shard]
        $status = if ($ExitCodes[$shard] -eq 0) { "PASS" } else { "FAIL (exit $($ExitCodes[$shard]))" }
        Write-Host ""
        Write-Host "==================== Shard: $shard [$status] ===================="
        docker logs $name
    }

    Write-Host ""
    Write-Host "==================== Summary ===================="
    foreach ($shard in $Shards) {
        $status = if ($ExitCodes[$shard] -eq 0) { "PASS" } else { "FAIL (exit $($ExitCodes[$shard]))" }
        Write-Host "  $shard`: $status"
    }

    if ($Failed) {
        exit 1
    }
}
finally {
    foreach ($name in $Containers.Values) {
        docker rm -f $name 2>$null | Out-Null
    }
}
