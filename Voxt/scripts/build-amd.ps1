# PowerShell 7, Windows x64. Run from a clean checkout of Voxt.
param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Site,
    [Parameter(Mandatory)][string]$Cache
)
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $Python = (Resolve-Path -LiteralPath $Python).Path
    $Site = (Resolve-Path -LiteralPath $Site).Path
    if (-not [IO.Path]::IsPathFullyQualified($Cache)) { throw 'Use an absolute cache path.' }
    $res = 'resources/windows-amd64'
    $bin = "$res/omni/bin"
    if (Test-Path "$res/omni") {
        $unexpected = Get-ChildItem "$res/omni" -Recurse -File -Force |
            Where-Object { $_.Name -notin 'engine.py','service.py','dflash.py' }
        if ($unexpected) { throw 'Use a clean checkout without the CUDA runtime or local config.' }
    }
    New-Item -ItemType Directory -Force $bin,$Cache | Out-Null
    Copy-Item amd/engine.py,amd/service.py,amd/dflash.py -Destination $bin -Force
    $flags, $cgo = $env:GOFLAGS, $env:CGO_ENABLED
    $bytes = [IO.File]::ReadAllBytes("$pwd/mygo.json")
    try {
        $env:CGO_ENABLED = '0'
        $env:GOFLAGS = "$flags -tags=voxt_amd".Trim()
        $config = Get-Content mygo.json -Raw | ConvertFrom-Json
        $config.version = '2.2.1-beta.20261224.4.amd.3'
        $config | ConvertTo-Json -Depth 20 | Set-Content mygo.json -Encoding utf8NoBOM
        go build -trimpath -ldflags='-s -w -H=windowsgui' -o "$res/voxtnew-helper.exe" ./helper-windows
        if ($LASTEXITCODE) { throw 'Helper build failed.' }
        go tool mygo build -platform windows/amd64 -o build/amd
        if ($LASTEXITCODE) { throw 'Voxt build failed.' }
    } finally {
        $env:GOFLAGS, $env:CGO_ENABLED = $flags, $cgo
        [IO.File]::WriteAllBytes("$pwd/mygo.json",$bytes)
    }
    # Only the unpacked build is configured for this machine.
    $dist = 'build/amd/windows-amd64'
    @{python=$Python;site=$Site;cache=$Cache} | ConvertTo-Json |
        Set-Content "$dist/omni/bin/runtime.json" -Encoding utf8NoBOM
    Write-Output "Use the unpacked executable at $pwd\$dist\Voxt.exe"
} finally {
    Pop-Location
}
