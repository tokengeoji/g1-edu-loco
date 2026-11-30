# Author: Codex (IIC)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$viewer = Join-Path $PSScriptRoot '..\g1_depth_monitor.py'
$manifestPath = Join-Path $PSScriptRoot 'runtime.json'
$cache = Join-Path $env:LOCALAPPDATA 'G1DepthMonitor'
$revision = (Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash.Substring(0, 16)
$runtime = Join-Path $cache "win64-$revision"
$python = Join-Path $runtime 'python.exe'

try {
    if (!(Test-Path -LiteralPath $viewer -PathType Leaf)) {
        throw "Cannot find $viewer. Extract the full GitHub ZIP and keep the tools directory together."
    }
    if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
        $manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
        $stage = Join-Path $cache ([Guid]::NewGuid().ToString('N'))
        $stagedRuntime = Join-Path $stage 'runtime'
        [void][IO.Directory]::CreateDirectory($stagedRuntime)
        try {
            Write-Host 'Preparing the Windows x64 depth monitor (first launch)...'
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            $archive = Join-Path $stage 'python.zip'
            Invoke-WebRequest -UseBasicParsing -Uri $manifest.python.url -OutFile $archive -TimeoutSec 120
            if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $manifest.python.sha256) {
                throw 'Invalid SHA-256 for the embedded Windows Python download.'
            }
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            [IO.Compression.ZipFile]::ExtractToDirectory($archive, $stagedRuntime)
            $stagedPython = Join-Path $stagedRuntime 'python.exe'
            & $stagedPython (Join-Path $PSScriptRoot 'install_wheels.py') $manifestPath $stagedRuntime
            if ($LASTEXITCODE -ne 0) { throw 'Could not prepare the Windows packages.' }
            & $stagedPython -B -c 'import cv2, numpy; from cyclonedds.domain import DomainParticipant'
            if ($LASTEXITCODE -ne 0) { throw 'Could not load OpenCV, NumPy or Cyclone DDS on this Windows PC.' }
            # A concurrent first launch may finish first. Each staging path is private.
            try {
                [IO.Directory]::Move($stagedRuntime, $runtime)
            } catch [IO.IOException] {
                if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw }
            }
        } finally {
            if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
        }
    }
    & $python $viewer --source dds --domain 0 --address 192.168.123.99 @args
    exit $LASTEXITCODE
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
