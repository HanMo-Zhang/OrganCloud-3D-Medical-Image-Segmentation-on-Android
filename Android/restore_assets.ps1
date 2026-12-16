# 从交付 APK 里提取 assets 回来
#
# 为什么需要这个脚本：
#   仓库为了精简（1.7 GiB → 0.55 GiB），把 Android/app/src/main/assets 里的
#   大文件（3 个 onnx + s0058，共 287 MiB）删掉了。
#   但 Android Studio 的 Run 需要它们才能把内置模型/病例打进 APK。
#
# 用法（1 秒）：
#   cd Android
#   .\restore_assets.ps1
#
# 会从 Android/OrganCloud-*.apk（最新的那个）里提取：
#   assets/models/*.onnx          → app/src/main/assets/models/
#   assets/dataset_phone/s0058/*  → app/src/main/assets/dataset_phone/s0058/
#   assets/dataset_phone/index.json
#
# 如果 Apk 参数不给，自动找 OrganCloud-*.apk 里版本号最大的那个。

param(
    [string]$Apk = ""
)

$ErrorActionPreference = 'Stop'
$androidDir = $PSScriptRoot
$assetsDir = Join-Path $androidDir 'app\src\main\assets'

# ---------- 找 APK ----------
if (-not $Apk) {
    $cands = Get-ChildItem $androidDir -Filter 'OrganCloud-*.apk' -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending
    if (-not $cands) {
        Write-Host "[FATAL] 在 $androidDir 找不到 OrganCloud-*.apk" -ForegroundColor Red
        Write-Host "        先构建一个：.\build_apk.ps1"
        Write-Host "        或者手动指定：.\restore_assets.ps1 -Apk xxx.apk"
        exit 1
    }
    $Apk = $cands[0].FullName
}

if (-not (Test-Path $Apk)) {
    Write-Host "[FATAL] 找不到 $Apk" -ForegroundColor Red
    exit 1
}

Write-Host "[info] 从 $((Split-Path $Apk -Leaf)) 提取 assets ..." -ForegroundColor Cyan

# ---------- 提取 ----------
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::OpenRead((Resolve-Path $Apk))
$n = 0
$bytes = 0

try {
    foreach ($e in $zip.Entries) {
        if ($e.FullName -notlike 'assets/*') { continue }
        if ($e.FullName -like 'assets/dexopt/*') { continue }   # AAPT 自己加的，不要

        $rel = $e.FullName.Substring(7)                        # 去掉 'assets/'
        if ($rel -eq '' -or $rel -eq 'README.md') { continue } # 保留本地 README

        $dst = Join-Path $assetsDir ($rel -replace '/', '\')
        $dir = Split-Path $dst -Parent
        if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }

        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $dst, $true)
        Write-Host ("  + {0,-46} {1,8:N1} MiB" -f $rel, ($e.Length / 1MB))
        $n++
        $bytes += $e.Length
    }
}
finally {
    $zip.Dispose()
}

Write-Host ""
if ($n -eq 0) {
    Write-Host "[FATAL] APK 里没有 assets —— 这个 APK 可能是『空包』" -ForegroundColor Red
    Write-Host "        要先有资产的 APK 才能提取。见 README_phone.md §4.1"
    exit 1
}

Write-Host ("[done] 提取 {0} 个文件, {1:N1} MiB" -f $n, ($bytes / 1MB)) -ForegroundColor Green
Write-Host ""
Write-Host "现在可以在 Android Studio 里 Run 了。" -ForegroundColor Cyan
Write-Host "⚠️ 下次精简仓库时别再删 assets —— 想删就先留着那个 OrganCloud-*.apk（它里面有备份）"
