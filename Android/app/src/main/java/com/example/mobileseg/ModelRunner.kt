package com.example.mobileseg

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.File
import java.nio.FloatBuffer

/** 一个可用模型的描述 */
data class ModelEntry(
    val name: String,        // 模型名，如 CMUNeXt
    val builtIn: Boolean,    // true = 打包在 assets 里，false = 用户导入
    val sizeBytes: Long
) {
    /** Spinner 里显示的文字 */
    val displayName: String get() = "$name  [${if (builtIn) "内置" else "导入"}]"
    val sizeMB: Double get() = sizeBytes / 1024.0 / 1024.0
}

/**
 * ONNX Runtime 封装（多模型）
 *
 * 模型来源优先级：
 *   1. /sdcard/Android/data/com.example.mobileseg/files/models/<name>.onnx  —— 用户导入
 *   2. assets/models/<name>.onnx                                             —— 内置
 *
 * 模型 I/O：
 *   输入  name="input"   shape=[1, K, H, W]  float32
 *   输出  name="logits"  shape=[1, C, H, W]  float32
 *
 * K（2.5D 层数）和 C（类别数）**从导出的 ONNX shape 里读**，不硬编码 ——
 * 这样 UNetplus（K=3，ResNet34 骨干硬编码 3 通道）也能直接跑，
 * 用户导入任意 K 的模型也不用改代码。
 *
 * 两个必须遵守的约束（踩过的坑）：
 *   1. OnnxTensor / OrtSession.Result 是 native 资源，必须 close()
 *      不关会 native OOM，Java 堆里完全看不出来，极难排查
 *   2. 输入输出 buffer 在外部复用，不要每层都 createTensor
 *      350 层 × 每次分配 1.3 MB 会明显拖慢
 */
class ModelRunner(context: Context, val modelName: String) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val outputName: String
    private var modelSourceDesc: String = ""

    /** 2.5D 堆叠层数，从 ONNX 输入 shape 读出来的 */
    val k: Int

    /** 类别数，从 ONNX 输出 shape 读出来的 */
    val numClasses: Int

    init {
        val appCtx = context.applicationContext

        // ---------- 1. 找模型文件（先用户导入，后内置）----------
        val extModel = File(File(appCtx.getExternalFilesDir(null), MODELS_DIR), "$modelName.onnx")

        val bytes: ByteArray = if (extModel.exists()) {
            modelSourceDesc = "外部 ${extModel.length() / 1024 / 1024} MB"
            extModel.readBytes()
        } else {
            // assets 里的模型：用 openFd + FileChannel 直接读 APK 内的字节
            // 不用 assets.open()：AssetInputStream 对大文件(>1MB)的读取在某些
            // Android 版本上会截断，导致 ORT 报 ORT_INVALID_PROTOBUF（GM1910 实测）
            val assetPath = "$MODELS_DIR/$modelName.onnx"
            val b = try {
                readAssetByFd(appCtx, assetPath)
            } catch (e: Exception) {
                android.util.Log.w("ModelRunner", "openFd 读取失败(${e.message})，回落 open()")
                appCtx.assets.open(assetPath).use { it.readBytes() }
            }
            modelSourceDesc = "assets ${b.size / 1024 / 1024} MB"
            b
        }

        // 诊断日志
        val head = (0 until 4).joinToString(" ") { "%02X".format(bytes[it]) }
        android.util.Log.d("ModelRunner", "load $modelName: ${bytes.size} bytes, head=$head, src=$modelSourceDesc")

        // ---------- 2. 创建 session ----------
        val opts = OrtSession.SessionOptions()
        // 默认纯 CPU。想试 NNAPI 可解开下面一行，但模型里有 33 个 Erf（GELU），
        // NNAPI 不支持会导致子图切分，实测反而更慢。
        // opts.addNnapi()
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)

        session = env.createSession(bytes, opts)
        inputName = session.inputNames.first()
        outputName = session.outputNames.first()

        // ---------- 3. 从 shape 推断 K 和类别数 ----------
        val inShape = (session.inputInfo.values.first().info as? TensorInfo)?.shape
        val outShape = (session.outputInfo.values.first().info as? TensorInfo)?.shape

        k = if (inShape != null && inShape.size >= 2 && inShape[1] > 0) inShape[1].toInt() else 5
        numClasses = if (outShape != null && outShape.size >= 2 && outShape[1] > 0) outShape[1].toInt() else 14
    }

    fun sourceDescription(): String = modelSourceDesc

    fun info(): String {
        val i = session.inputInfo.values.first()
        val o = session.outputInfo.values.first()
        return "input=$inputName ${i.info} | output=$outputName ${o.info}"
    }

    /**
     * 单层推理。
     *
     * @param inputBuf 已填好的输入，长度 = K*H*W，值域 [0,1]
     * @param outBuf   输出缓冲，长度 = C*H*W，函数内会覆写
     */
    fun run(inputBuf: FloatArray, outBuf: FloatArray, k: Int, h: Int, w: Int) {
        val shape = longArrayOf(1, k.toLong(), h.toLong(), w.toLong())

        OnnxTensor.createTensor(env, FloatBuffer.wrap(inputBuf), shape).use { input ->
            session.run(mapOf(inputName to input)).use { result ->
                val outTensor = result.get(0) as OnnxTensor
                // 直接拿 FloatBuffer，避免嵌套数组装箱
                val fb: FloatBuffer = outTensor.floatBuffer
                fb.rewind()
                fb.get(outBuf, 0, outBuf.size)
            }
        }
    }

    fun close() {
        session.close()
    }

    companion object {
        const val MODELS_DIR = "models"

        /**
         * 用 openFd + FileChannel 读 assets 里的文件。
         *
         * 只在 **noCompress** 的资源上可用（build.gradle 配了 `noCompress 'onnx'`），
         * 因为我们这里不做解压，直接读 APK 内的原始字节。
         *
         * 为什么不用 `assets.open().readBytes()`：
         * AssetInputStream 对 >1MB 的文件在某些 Android 版本上会短读
         * （GM1910 / Android 10 实测 12.7 MB 的 onnx 被判成 ORT_INVALID_PROTOBUF）。
         */
        private fun readAssetByFd(ctx: Context, assetPath: String): ByteArray {
            val afd = ctx.assets.openFd(assetPath)
            try {
                val len = afd.length
                require(len in 0..Int.MAX_VALUE.toLong()) { "asset 太大: $len" }
                val n = len.toInt()
                val buf = ByteArray(n)

                java.io.FileInputStream(afd.fileDescriptor).use { fis ->
                    val ch = fis.channel
                    ch.position(afd.startOffset)          // asset 在 APK 里的偏移
                    val bb = java.nio.ByteBuffer.wrap(buf)
                    var got = 0
                    while (got < n) {
                        val r = ch.read(bb)
                        if (r < 0) break
                        got += r
                    }
                    if (got != n) throw java.io.IOException("读取不全: $got / $n")
                }
                return buf
            } finally {
                // fis 已经关掉 fd；afd.close() 再关会抛 IOException，忽略
                try { afd.close() } catch (e: Exception) { }
            }
        }

        /** 打包在 assets 里的模型（按推荐顺序，CMUNeXt 最小最快放第一个） */
        val BUILT_IN: List<String> = listOf("CMUNeXt", "U_Net", "UNet3plus")

        /** 用户导入的模型名（files/models 目录下的 .onnx 文件） */
        fun importedNames(context: Context): List<String> {
            val dir = File(context.applicationContext.getExternalFilesDir(null), MODELS_DIR)
            if (!dir.exists()) return emptyList()
            return (dir.listFiles() ?: emptyArray())
                .filter { it.isFile && it.name.endsWith(".onnx", ignoreCase = true) }
                .map { it.name.substringBeforeLast('.') }
                .sorted()
        }

        /**
         * 所有可用模型：内置在前，用户导入的在后。
         * 同名时优先用户导入的那份（`ModelRunner` 内部也是这个优先级）。
         */
        fun listModels(context: Context): List<ModelEntry> {
            val appCtx = context.applicationContext
            val out = mutableListOf<ModelEntry>()
            val imported = importedNames(appCtx)

            for (name in BUILT_IN) {
                // 若用户导入了同名模型，用它的实际大小标记
                if (name in imported) {
                    val f = File(File(appCtx.getExternalFilesDir(null), MODELS_DIR), "$name.onnx")
                    out.add(ModelEntry(name, false, f.length()))
                } else {
                    val size = try {
                        appCtx.assets.openFd("$MODELS_DIR/$name.onnx").use { it.length }
                    } catch (e: Exception) {
                        0L
                    }
                    out.add(ModelEntry(name, true, size))
                }
            }

            // 用户导入的、不在内置列表里的
            for (name in imported) {
                if (name !in BUILT_IN) {
                    val f = File(File(appCtx.getExternalFilesDir(null), MODELS_DIR), "$name.onnx")
                    out.add(ModelEntry(name, false, f.length()))
                }
            }
            return out
        }

        /** 默认选中的模型 */
        fun defaultModelName(): String = BUILT_IN.first()
    }
}
