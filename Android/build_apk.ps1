# OrganCloud 一键打包脚本
#
# 用法：
#   .\build_apk.ps1                     # 自动找 JDK 17
#   .\build_apk.ps1 -Jdk "D:\Env\jdk-17"  # 指定 JDK
#   .\build_apk.ps1 -Clean              # 先 clean 再打包
#
# 产物：app\build\outputs\apk\release\app-release.apk

param(
    [string]$Jdk = "",
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

# ---------- 1. 找 JDK 17 ----------
if (-not $Jdk) {
    $candidates = @(
        "D:\Env\jdk-17",
        "D:\Env\Java\jdk-17",
        "C:\Program Files\Java\jdk-17",
        "C:\Program Files\Eclipse Adoptium\jdk-17*",
        "$env:LOCALAPPDATA\Programs\Eclipse Adoptium\jdk-17*",
        "$env:TEMP\jdk-17*"
    )
    foreach ($c in $candidates) {
        $found = Get-ChildItem $c -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $found -and (Test-Path $c)) { $found = Get-Item $c }
        if ($found -and (Test-Path (Join-Path $found.FullName 'bin\javac.exe'))) {
            $Jdk = $found.FullName
            break
        }
    }
}

if (-not $Jdk -or -not (Test-Path (Join-Path $Jdk 'bin\javac.exe'))) {
    Write-Host "[FATAL] 找不到 JDK 17" -ForegroundColor Red
    Write-Host "        下载：https://aka.ms/download-jdk/microsoft-jdk-17-windows-x64.zip"
    Write-Host "        解压后用 -Jdk 参数指定路径"
    exit 1
}

$ver = & (Join-Path $Jdk 'bin\java.exe') -version 2>&1 | Select-Object -First 1
Write-Host "[info] JDK: $Jdk" -ForegroundColor Cyan
Write-Host "[info] $ver" -ForegroundColor Cyan

if ($ver -notmatch '17\.') {
    Write-Host "[warn] 这个 JDK 不是 17，AGP 8.1.4 可能构建失败" -ForegroundColor Yellow
}

# ---------- 2. 环境变量 ----------
$env:JAVA_HOME = $Jdk
$env:PATH = "$Jdk\bin;$env:PATH"

# ---------- 3. 构建 ----------
$args = @('assembleRelease', '--no-daemon')
if ($Clean) { $args = @('clean') + $args }

Write-Host ""
Write-Host "[build] gradlew $($args -join ' ')" -ForegroundColor Cyan
& .\gradlew.bat @args

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "[FATAL] 构建失败 (exit $LASTEXITCODE)" -ForegroundColor Red
    exit $LASTEXITCODE
}

# ---------- 4. 报告产物 ----------
$apk = "app\build\outputs\apk\release\app-release.apk"
if (Test-Path $apk) {
    $f = Get-Item $apk
    Write-Host ""
    Write-Host "[done] APK 已生成" -ForegroundColor Green
    Write-Host "       路径: $($f.FullName)"
    Write-Host ("       大小: {0:N1} MB" -f ($f.Length / 1MB))
    Write-Host ""
    Write-Host "安装到已连接设备："
    Write-Host "       adb install -r `"$($f.FullName)`""
} else {
    Write-Host "[warn] 构建成功但没找到 $apk" -ForegroundColor Yellow
}

# ---------- 5. 提示安装 ----------
Write-Host ""
Write-Host "安装命令：" -ForegroundColor Cyan
Write-Host "       adb install -r `"$((Get-Item $apk).FullName)`""
Write-Host ""
Write-Host "注意：如果手机上装过 debug 版（签名不同），需要先卸载：" -ForegroundColor Yellow
Write-Host "       adb uninstall com.example.mobileseg"
Write-Host "       （会删除 App 私有目录数据，建议先备份）"
