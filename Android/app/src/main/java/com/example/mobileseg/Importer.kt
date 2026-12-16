package com.example.mobileseg

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import java.io.File

/**
 * 从系统文件选择器（SAF）导入模型和数据到 App 私有目录
 *
 * 为什么复制而不是直接读 Uri：
 *   1. SAF 的 DocumentFile 每次读都走 ContentProvider，比直接 File IO 慢 3-5 倍
 *   2. 推理要反复读 volume.bin（350 层循环），用 SAF 会拖垮性能
 *   3. 复制一次到私有目录后，VolumeLoader / ModelRunner 完全不用改
 *   4. 不需要任何存储权限，重启后也不会因为 Uri 失效而读不到
 */
object Importer {

    data class Result(
        val ok: Boolean,
        val message: String,
        val detail: String = "",
        val count: Int = 0
    )

    // ==================================================================
    // 导入模型：单个 .onnx 文件 -> files/models/<原文件名>.onnx
    //
    // 用原文件名而不是固定 CMUNeXt.onnx，这样用户可以导入多个模型共存
    // （比如 UNetplus），在 App 的模型下拉框里切换。
    // 同名会覆盖旧的。
    // ==================================================================
    fun importModel(context: Context, uri: Uri): Result {
        return try {
            val dir = File(context.getExternalFilesDir(null), ModelRunner.MODELS_DIR)
            dir.mkdirs()

            // 从 uri 拿原文件名
            val displayName = queryDisplayName(context, uri) ?: "imported_model.onnx"
            var base = displayName.substringBeforeLast('.')
            if (base.isBlank()) base = "imported_model"
            // 只保留安全字符（字母/数字/下划线/连字符/中文），避免路径穿越
            base = base.replace(Regex("[^A-Za-z0-9_\\-\\u4e00-\\u9fa5]"), "_")

            val dst = File(dir, "$base.onnx")
            val tmp = File(dir, "$base.onnx.tmp")

            context.contentResolver.openInputStream(uri)?.use { input ->
                tmp.outputStream().use { output ->
                    input.copyTo(output, bufferSize = 1 shl 16)
                }
            } ?: return Result(false, "无法打开选中的文件")

            if (dst.exists()) dst.delete()
            tmp.renameTo(dst)

            val mb = dst.length() / 1024.0 / 1024.0
            if (mb < 1.0) {
                return Result(false, "文件太小（${"%.2f".format(mb)} MB），可能选错了")
            }
            Result(true, "已导入 $base（${"%.1f".format(mb)} MB）")
        } catch (e: Exception) {
            Result(false, e.message ?: e.javaClass.simpleName)
        }
    }

    /** 从 content uri 查显示名 */
    private fun queryDisplayName(context: Context, uri: Uri): String? {
        return try {
            context.contentResolver.query(
                uri, arrayOf(android.provider.OpenableColumns.DISPLAY_NAME), null, null, null
            )?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        } catch (e: Exception) {
            null
        }
    }

    // ==================================================================
    // 导入数据：目录 -> files/dataset_phone/
    //
    // 支持三种选法：
    //   1. 选 dataset_phone 目录本身（里面是 s00xx/ + index.json）
    //   2. 选它的父目录（比如 Download，里面有 dataset_phone 子目录）
    //   3. 选某一层包含 s00xx 子目录的任意目录
    // ==================================================================
    fun importDataset(
        context: Context,
        treeUri: Uri,
        clearOthersOnSingleCase: Boolean = false,
        onProgress: (String) -> Unit = {}
    ): Result {
        return try {
            // 申请持久化读权限（同一会话不申请也能用，但申请了更稳）
            try {
                context.contentResolver.takePersistableUriPermission(
                    treeUri, Intent.FLAG_GRANT_READ_URI_PERMISSION
                )
            } catch (_: Exception) {
                // 有些 provider 不支持持久化，忽略
            }

            val picked = DocumentFile.fromTreeUri(context, treeUri)
                ?: return Result(false, "无法访问该目录", "DocumentFile.fromTreeUri 返回 null")

            val pickedName = picked.name ?: "(未知)"

            // 逐层向下找：谁的子项里有 s00xx/volume.bin
            val searchLog = StringBuilder()
            val dataRoot = findDataRoot(picked, searchLog, 0)
                ?: return Result(
                    false,
                    "选中的目录里没找到病例数据",
                    "选中的是「$pickedName」\n" +
                            searchLog.toString().trimEnd() + "\n" +
                            "需要选中的目录里直接包含 s00xx 这样的病例子目录，\n" +
                            "且每个病例目录里有 volume.bin"
                )

            val rootName = dataRoot.name ?: "(未知)"
            val dstRoot = File(context.getExternalFilesDir(null), "dataset_phone")

            // ==========================================================
            // 情况 A：用户直接选了一个病例目录（自己含 volume.bin）
            //          -> 单病例导入，保留其他已有病例
            // ==========================================================
            val isSingleCase = dataRoot.findFile("volume.bin") != null
            if (isSingleCase) {
                dstRoot.mkdirs()

                // 用户选择「仅保留这一个」时，先清掉其他病例
                var removed = 0
                if (clearOthersOnSingleCase && dstRoot.exists()) {
                    (dstRoot.listFiles() ?: emptyArray()).forEach { f ->
                        if (f.isDirectory && f.name != rootName) {
                            f.deleteRecursively()
                            removed++
                        }
                    }
                }

                onProgress("导入病例 $rootName ...")

                val outDir = File(dstRoot, rootName)
                outDir.mkdirs()
                var n = 0
                for (f in dataRoot.listFiles()) {
                    if (!f.isFile) continue
                    val fname = f.name ?: continue
                    context.contentResolver.openInputStream(f.uri)?.use { input ->
                        File(outDir, fname).outputStream().use { out ->
                            input.copyTo(out, bufferSize = 1 shl 16)
                        }
                    }
                    n++
                }
                if (n == 0) {
                    return Result(false, "病例目录是空的", "「$rootName」里没有任何文件")
                }
                onProgress("完成")

                val hasGt = dataRoot.findFile("label.bin") != null
                val note = buildString {
                    if (clearOthersOnSingleCase) append("已清空其他 $removed 个病例；")
                    else append("其他病例保持不变；")
                    append(if (hasGt) "含金标准，可算 Dice" else "无金标准，只能推理")
                }
                return Result(
                    true,
                    "已导入病例 $rootName（$n 个文件）",
                    note,
                    1
                )
            }

            // ==========================================================
            // 情况 B：选的是数据集根目录（里面有多个 s00xx）
            //          -> 清空重导
            // ==========================================================
            onProgress("找到数据根目录：$rootName")

            val children = dataRoot.listFiles()
            if (children.isEmpty()) {
                return Result(false, "目录是空的", "「$rootName」下没有任何文件或子目录")
            }

            val validCases = children.filter { d ->
                d.isDirectory && d.findFile("volume.bin") != null
            }
            if (validCases.isEmpty()) {
                val names = children.take(10).joinToString(", ") { it.name ?: "?" }
                return Result(
                    false,
                    "「$rootName」里没找到有效病例",
                    "该目录下的前几项：$names\n" +
                            "需要 s00xx 目录里直接有 volume.bin"
                )
            }

            if (dstRoot.exists()) dstRoot.deleteRecursively()
            dstRoot.mkdirs()

            var caseCount = 0
            var fileCount = 0
            var withGt = 0

            for (child in children) {
                val name = child.name ?: continue

                if (child.isDirectory) {
                    if (child.findFile("volume.bin") == null) continue
                    if (child.findFile("label.bin") != null) withGt++
                    onProgress("复制病例 $name ...")
                    val outDir = File(dstRoot, name)
                    outDir.mkdirs()

                    for (f in child.listFiles()) {
                        if (!f.isFile) continue
                        val fname = f.name ?: continue
                        context.contentResolver.openInputStream(f.uri)?.use { input ->
                            File(outDir, fname).outputStream().use { output ->
                                input.copyTo(output, bufferSize = 1 shl 16)
                            }
                        }
                        fileCount++
                    }
                    caseCount++
                } else {
                    // 顶层文件（index.json / meta.json）
                    context.contentResolver.openInputStream(child.uri)?.use { input ->
                        File(dstRoot, name).outputStream().use { output ->
                            input.copyTo(output, bufferSize = 1 shl 16)
                        }
                    }
                    fileCount++
                }
            }

            onProgress("完成")
            val gtNote = when {
                withGt == caseCount -> "全部含金标准"
                withGt == 0 -> "无金标准，只能推理"
                else -> "$withGt/$caseCount 含金标准"
            }
            Result(true, "$caseCount 个病例，$fileCount 个文件", gtNote, caseCount)
        } catch (e: Exception) {
            Result(false, e.message ?: e.javaClass.simpleName,
                e.stackTraceToString().take(400))
        }
    }

    /**
     * 只探测不复制：判断选中的是单个病例目录还是整个数据集目录
     * @return 单病例时返回病例名，否则返回 null
     */
    fun probeSingleCase(context: Context, treeUri: Uri): String? {
        return try {
            val picked = DocumentFile.fromTreeUri(context, treeUri) ?: return null
            val found = findDataRoot(picked, StringBuilder(), 0) ?: return null
            if (found.findFile("volume.bin") != null) found.name else null
        } catch (e: Exception) {
            null
        }
    }

    /**
     * 从 picked 开始逐层往下找数据根目录
     *
     * 返回的三种情况：
     *   1. 目录自身含 volume.bin  -> 单病例目录（用户直接选了某个 s00xx）
     *   2. 子目录里含 volume.bin  -> 数据集根目录（里面有多个 s00xx）
     *   3. 都不是，往下找一层    -> 比如选了 Download，里面有 dataset_phone
     */
    private fun findDataRoot(dir: DocumentFile, log: StringBuilder, depth: Int): DocumentFile? {
        if (depth > 3) return null
        val name = dir.name ?: "?"

        // ---- 情况 1：自己就是病例目录 ----
        if (dir.findFile("volume.bin") != null) {
            log.append("  「$name」自身含 volume.bin -> 单病例目录\n")
            return dir
        }

        val children = try {
            dir.listFiles()
        } catch (e: Exception) {
            log.append("  读「$name」失败：${e.javaClass.simpleName}\n")
            return null
        }

        val dirs = children.filter { it.isDirectory }
        val validHere = dirs.count { it.findFile("volume.bin") != null }

        log.append("  「$name」: ${children.size} 项（${dirs.size} 个目录，其中 $validHere 个含 volume.bin）\n")

        // ---- 情况 2：本层就有病例目录 ----
        if (validHere > 0) return dir

        // ---- 情况 3：往下找一层 ----
        for (d in dirs) {
            val found = findDataRoot(d, log, depth + 1)
            if (found != null) return found
        }
        return null
    }

    // ==================================================================
    // 查询当前状态
    // ==================================================================
    fun modelStatus(context: Context): String {
        val imported = ModelRunner.importedNames(context)
        return "内置 ${ModelRunner.BUILT_IN.size} 个，导入 ${imported.size} 个"
    }

    fun datasetStatus(context: Context): String {
        // 内置病例数走 VolumeLoader（它读 index.json，不用 assets.list —— 见那里的注释）
        val builtIn = try {
            VolumeLoader(context).builtInCount()
        } catch (e: Exception) {
            0
        }
        val dir = File(context.getExternalFilesDir(null), "dataset_phone")
        val user = if (dir.exists()) {
            (dir.listFiles() ?: emptyArray())
                .count { it.isDirectory && File(it, "volume.bin").exists() }
        } else 0

        return when {
            builtIn == 0 && user == 0 -> "未导入"
            user == 0 -> "$builtIn 个内置"
            builtIn == 0 -> "$user 个导入"
            else -> "$builtIn 内置 + $user 导入"
        }
    }
}
