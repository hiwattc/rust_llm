# RustLLM Windows 빌드 (설치 파일 하나 생성)
#
#   .\scripts\build-windows.ps1 -Backend vulkan   # 기본. NVIDIA/AMD/Intel GPU 모두, 그래픽 드라이버만 있으면 동작
#   .\scripts\build-windows.ps1 -Backend cuda     # NVIDIA 전용, CUDA DLL 동봉 (설치 파일 수백 MB)
#   .\scripts\build-windows.ps1 -Backend cpu      # GPU 없이 CPU(AVX2)만
#
# 필요: Visual Studio 2022 Build Tools(C++), CMake, Rust(msvc), Node 18+
#       vulkan → Vulkan SDK (VULKAN_SDK 환경변수), cuda → CUDA Toolkit 12.8+ (CUDA_PATH 환경변수)
# 결과: dist-win\RustLLM_<버전>_x64_<backend>-setup.exe (이미지·음악 생성 엔진 rustllm-imagegen.exe, rustllm-music.exe 포함)

param(
    [ValidateSet("vulkan", "cuda", "cpu")]
    [string]$Backend = "vulkan",
    # CUDA 아키텍처: 86 = RTX 30, 89 = RTX 40, 120 = RTX 50 (Blackwell, CUDA 12.8 이상 필요)
    [string]$CudaArchs = "86-real;89-real;120-real"
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root

function Need($cmd, $hint) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { throw "$cmd 를 찾을 수 없습니다. $hint" }
}
Need cargo "Rust(https://rustup.rs, msvc 툴체인)를 설치하세요."
Need npm "Node.js 18 이상을 설치하세요."
Need cmake "CMake를 설치하세요 (winget install Kitware.CMake)."

# 앱과 함께 설치할 DLL (exe 옆에 놓임)
$dlls = New-Object System.Collections.Generic.List[string]

# MSVC 런타임 (llama.cpp가 C++ 표준 라이브러리 msvcp140.dll을 씀). 설치 안 된 PC에서도 실행되도록 앱에 넣는다.
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw "Visual Studio Build Tools(C++ 데스크톱 개발)를 설치하세요." }
# 가장 새 버전을 고른다: 최신 컴파일러로 빌드한 코드는 옛 msvcp140.dll(14.29 등)에서 std::mutex 크래시가 난다.
$crtDll = & $vswhere -latest -products * -find "VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT\msvcp140.dll" |
    Sort-Object { [version](Get-Item $_).VersionInfo.FileVersionRaw } -Descending | Select-Object -First 1
if (-not $crtDll) { throw "MSVC 재배포 런타임을 찾지 못했습니다 (Visual Studio의 C++ 도구 설치 확인)." }
$crtVer = [version](Get-Item $crtDll).VersionInfo.FileVersionRaw
if ($crtVer -lt [version]"14.40") { throw "MSVC 런타임이 너무 오래됐습니다 ($crtVer). Visual Studio 2022를 최신으로 업데이트하세요." }
Write-Host "MSVC 런타임 $crtVer : $(Split-Path $crtDll)"
Get-ChildItem (Split-Path $crtDll) -Filter *.dll | ForEach-Object { $dlls.Add($_.FullName) }

# MSVC 개발 환경 (cl/link를 PATH에). "Developer PowerShell"에서 실행했다면 이미 되어 있음.
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { throw "Visual Studio의 C++ 빌드 도구(MSVC x64)를 찾지 못했습니다." }
    Import-Module (Join-Path $vs "Common7\Tools\Microsoft.VisualStudio.DevShell.dll")
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments "-arch=x64 -host_arch=x64" | Out-Null
}
# llama.cpp는 Ninja로 빌드 (Visual Studio 생성기는 Vulkan 셰이더 생성 단계를 병렬 빌드에서 순서가 꼬여 실패함)
if (-not $env:CMAKE_GENERATOR) {
    Need ninja "Ninja를 설치하세요 (winget install Ninja-build.Ninja)."
    $env:CMAKE_GENERATOR = "Ninja"
}

$features = @()
switch ($Backend) {
    "vulkan" {
        if (-not $env:VULKAN_SDK) { throw "Vulkan SDK를 설치하세요 (https://vulkan.lunarg.com). VULKAN_SDK 환경변수가 필요합니다." }
        $features = @("--features", "vulkan")
        # Vulkan 로더도 앱에 넣는다: GPU 드라이버가 없는 PC(VM 등)에서도 실행은 되고 CPU로 동작
        $loader = @((Join-Path $env:VULKAN_SDK "Bin\vulkan-1.dll"), (Join-Path $env:WINDIR "System32\vulkan-1.dll")) |
            Where-Object { Test-Path $_ } | Select-Object -First 1
        if ($loader) { $dlls.Add($loader) } else { Write-Warning "vulkan-1.dll을 찾지 못해 동봉하지 않습니다." }
    }
    "cuda" {
        if (-not $env:CUDA_PATH) { throw "CUDA Toolkit 12.8 이상을 설치하세요. CUDA_PATH 환경변수가 필요합니다." }
        if (-not $env:CMAKE_CUDA_ARCHITECTURES) { $env:CMAKE_CUDA_ARCHITECTURES = $CudaArchs }
        $features = @("--features", "cuda")
        # 앱이 직접 링크하는 CUDA 런타임 (드라이버의 nvcuda.dll은 NVIDIA 드라이버가 제공)
        foreach ($pattern in "cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll") {
            $f = Get-ChildItem (Join-Path $env:CUDA_PATH "bin") -Filter $pattern -Recurse | Select-Object -First 1
            if (-not $f) { throw "$pattern 을 $env:CUDA_PATH\bin 에서 찾지 못했습니다." }
            $dlls.Add($f.FullName)
        }
    }
}

# 이미지 생성 엔진 (stable-diffusion.cpp). ggml이 llama.cpp와 겹치므로 별도 exe로 만들어 앱 옆에 넣는다.
node scripts\build-imagegen.mjs $Backend
if ($LASTEXITCODE) { throw "이미지 생성 엔진 빌드 실패" }
# 음악 생성 엔진 (acestep.cpp, music/acestep.cpp 서브모듈)
node scripts\build-music.mjs $Backend
if ($LASTEXITCODE) { throw "음악 생성 엔진 빌드 실패" }

# DLL을 설치 폴더(exe 옆)에 넣고, 이미지 생성 엔진을 사이드카로 넣는 Tauri 설정 조각
$resources = [ordered]@{}
foreach ($d in $dlls) { $resources[$d] = Split-Path $d -Leaf }
$cfg = Join-Path ([System.IO.Path]::GetTempPath()) "rustllm-bundle-$Backend.json"
@{ bundle = @{ resources = $resources; externalBin = @("binaries/rustllm-imagegen", "binaries/rustllm-music") } } | ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 $cfg
Write-Host "동봉 DLL:"; $resources.Values | ForEach-Object { Write-Host "  $_" }

if (-not (Test-Path node_modules)) { npm ci; if ($LASTEXITCODE) { throw "npm ci 실패" } }

npx tauri build --bundles nsis --config $cfg @features
if ($LASTEXITCODE) { throw "빌드 실패" }

$target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $root "src-tauri\target" }
$setup = Get-ChildItem (Join-Path $target "release\bundle\nsis") -Filter *-setup.exe | Sort-Object LastWriteTime | Select-Object -Last 1
$version = (Get-Content src-tauri\tauri.conf.json -Raw | ConvertFrom-Json).version
New-Item -ItemType Directory -Force dist-win | Out-Null
$out = Join-Path $root "dist-win\RustLLM_${version}_x64_${Backend}-setup.exe"
Copy-Item $setup.FullName $out -Force
Write-Host ("완료: {0} ({1:N0} MB)" -f $out, ($setup.Length / 1MB))
