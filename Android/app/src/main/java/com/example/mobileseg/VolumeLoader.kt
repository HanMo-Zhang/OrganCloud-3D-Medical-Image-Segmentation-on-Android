package com.example.mobileseg

import android.content.Context
import org.json.JSONObject
import java.io.File

/**
 * 病例元信息，对应 <case>/meta.json
 */
data class CaseMeta(
    val case: String,
    val depth: Int,
    val height: Int,
    val width: Int,
    val numClasses: Int,
    val zScale: Float,          // z 方向相对 xy 的物理缩放（渲染时用）
    val organs: List<String>,
    val builtIn: Boolean = false // true = 来自 assets（随 App 打包），false = 用户导入
) {
    val planeSize: Int get() = height * width
    val volumeBytes: Long get() = depth.toLong() * planeSize
}

/**
 * 读病例数据，支持两种来源：
 *
 *   1. assets/dataset_phone/<case>/        —— 随 APK 打包的示例（s0058）
 *   2. files/dataset_phone/<case>/         —— 用户用「导入数据」放进来的
 *
 * 读取优先级：**用户目录 > assets**。
 * 所以用户导入一份同名的 s0058 会覆盖内置那份的行为（不删 assets，只是优先读用户的）。
 *
 * 目录结构（由服务器端 trans/dataset_trans.py 生成）：
 *     dataset_phone/
 *     ├── s0058/
 *     │   ├── volume.bin      uint8 [D, H, W]   (必需)
 *     │   ├── label.bin       uint8 [D, H, W]   (可选，算 Dice 用)
 *     │   └── meta.json       (必需)
 *     └── index.json
 */
class VolumeLoader(context: Context) {

    private val assets = context.applicationContext.assets
    private val rootDir: File = File(context.applicationContext.getExternalFilesDir(null), "dataset_phone")

    /**
     * 内置在 assets 里的病例名。
     *
     * ⚠️ **不能用 `assets.list("dataset_phone")`**：
     * AAPT2 打包时不写目录条目（zip 里只有 `assets/dataset_phone/s0058/label.bin`
     * 这种完整路径），`AssetManager.list()` 在 APK 模式下会返回空 ——
     * 真机实测：模型能读到（`ModelRunner` 用 `assets.openFd` 直接读文件），
     * 但病例列表是空的（界面显示「数据: 未导入」）。
     *
     * 所以改成读 `assets/dataset_phone/index.json`（打包时手工放进去的清单）。
     */
    private val builtInCases: List<String> by lazy {
        try {
            assets.open("dataset_phone/index.json").use { ins ->
                val j = JSONObject(ins.readBytes().toString(Charsets.UTF_8))
                val arr = j.optJSONArray("cases")
                if (arr == null) emptyList()
                else (0 until arr.length()).map { arr.getString(it) }
            }
        } catch (e: Exception) {
            // 兜底：index.json 没打进（比如自己填 assets 时忘了放）
            listOf("s0058")
        }
    }

    /** 内置病例数量（给 Importer.datasetStatus 用，不用再摸 assets.list） */
    fun builtInCount(): Int = builtInCases.size

    /** 用户导入的病例（目录里含 meta.json 才算） */
    private fun userCases(): List<String> {
        if (!rootDir.exists()) return emptyList()
        return (rootDir.listFiles() ?: emptyArray())
            .filter { it.isDirectory && File(it, "meta.json").exists() }
            .map { it.name }
    }

    /** 所有可用病例（内置 + 用户导入，去重排序） */
    fun listCases(): List<String> =
        (builtInCases + userCases()).distinct().sorted()

    /** 这个病例是否只存在于 assets（用户没导入过同名版本） */
    fun isBuiltIn(case: String): Boolean =
        builtInCases.contains(case) && !userCases().contains(case)

    fun rootPath(): String = rootDir.absolutePath

    /** 统一读文件：用户目录优先，回落 assets */
    private fun readBytes(case: String, name: String): ByteArray? {
        val f = File(rootDir, "$case/$name")
        if (f.exists()) return f.readBytes()
        return try {
            assets.open("dataset_phone/$case/$name").use { it.readBytes() }
        } catch (e: Exception) {
            null
        }
    }

    /** 读 meta.json */
    fun loadMeta(case: String): CaseMeta {
        val bytes = readBytes(case, "meta.json")
            ?: throw IllegalArgumentException("找不到 $case/meta.json（内置和用户目录里都没有）")

        val j = JSONObject(bytes.toString(Charsets.UTF_8))
        val organArr = j.optJSONArray("organs")
        val organs = if (organArr != null) {
            (0 until organArr.length()).map { organArr.getString(it) }
        } else {
            emptyList()
        }

        return CaseMeta(
            case = j.optString("case", case),
            depth = j.getInt("depth"),
            height = j.getInt("height"),
            width = j.getInt("width"),
            numClasses = j.optInt("num_classes", 14),
            zScale = j.optDouble("z_scale", 1.0).toFloat(),
            organs = organs,
            builtIn = isBuiltIn(case)
        )
    }

    /** 读推理输入 volume.bin -> uint8 [D*H*W] */
    fun loadVolume(case: String, meta: CaseMeta): ByteArray {
        val bytes = readBytes(case, "volume.bin")
            ?: throw IllegalArgumentException("找不到 $case/volume.bin")
        val expect = meta.volumeBytes
        require(bytes.size.toLong() == expect) {
            "volume.bin 大小不符：期望 $expect 字节，实际 ${bytes.size}"
        }
        return bytes
    }

    /** 读 GT 标签（可选）。文件不存在或大小不符时返回 null */
    fun loadLabel(case: String, meta: CaseMeta): ByteArray? = loadLabelChecked(case, meta).first

    /**
     * 读 GT 标签，并返回诊断信息
     * @return Pair(bytes, reason)  bytes=null 时 reason 说明原因；正常时 reason 为空串
     */
    fun loadLabelChecked(case: String, meta: CaseMeta): Pair<ByteArray?, String> {
        val bytes = readBytes(case, "label.bin")
            ?: return Pair(null, "没有 label.bin")

        val expect = meta.volumeBytes
        if (bytes.size.toLong() != expect) {
            return Pair(null, "label.bin 大小不符（期望 $expect 字节，实际 ${bytes.size}）")
        }
        return Pair(bytes, "")
    }
}
