package com.example.mobileseg

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope

/**
 * 点云提取：label map -> 表面顶点数组
 *
 * 算法：6 邻域判断。只保留与邻居标签不同的体素（即表面），
 *       内部体素被遮挡，画出来纯属浪费。
 *
 * 输出格式：每点 6 个 float -> [x, y, z, r, g, b]
 *
 * 性能：按 Z 层切块并行（默认最多 8 块）。
 *       单线程时 325×256×256 = 2130 万次迭代约 300–500 ms，
 *       8 核并行后降到 50–80 ms。
 */
object PointCloudExtractor {

    /** 三种显示模式 */
    enum class CloudMode(val label: String) {
        PRED("预测"),
        GT("金标准"),
        DIFF("差异")
    }

    /** 13 个器官 + 背景的颜色表（背景不用） */
    val ORGAN_COLORS: Array<FloatArray> = arrayOf(
        floatArrayOf(0.50f, 0.50f, 0.50f),  // 0 背景（不用）
        floatArrayOf(0.85f, 0.30f, 0.30f),  // 1  spleen        红
        floatArrayOf(0.30f, 0.55f, 0.90f),  // 2  kidney_right  蓝
        floatArrayOf(0.35f, 0.70f, 0.85f),  // 3  kidney_left   浅蓝
        floatArrayOf(0.95f, 0.80f, 0.25f),  // 4  gallbladder   黄
        floatArrayOf(0.70f, 0.35f, 0.65f),  // 5  liver         紫
        floatArrayOf(0.40f, 0.80f, 0.45f),  // 6  stomach       绿
        floatArrayOf(0.95f, 0.60f, 0.25f),  // 7  pancreas      橙
        floatArrayOf(0.90f, 0.45f, 0.70f),  // 8  adrenal_right 粉
        floatArrayOf(0.65f, 0.45f, 0.90f),  // 9  adrenal_left  淡紫
        floatArrayOf(0.55f, 0.85f, 0.75f),  // 10 esophagus     青绿
        floatArrayOf(0.85f, 0.75f, 0.40f),  // 11 duodenum      卡其
        floatArrayOf(0.45f, 0.65f, 0.55f),  // 12 colon         橄榄
        floatArrayOf(0.75f, 0.55f, 0.35f),  // 13 urinary_bladder 棕
    )

    val ORGAN_NAMES: Array<String> = arrayOf(
        "背景", "spleen", "kidney_right", "kidney_left", "gallbladder",
        "liver", "stomach", "pancreas", "adrenal_gland_right", "adrenal_gland_left",
        "esophagus", "duodenum", "colon", "urinary_bladder"
    )

    // ---- 差异模式的三种高亮色 ----
    val FP_COLOR    = floatArrayOf(1.00f, 0.15f, 0.15f)  // 红：多分了（假阳性）
    val FN_COLOR    = floatArrayOf(0.15f, 0.50f, 1.00f)  // 蓝：漏分了（假阴性）
    val WRONG_COLOR = floatArrayOf(1.00f, 0.90f, 0.15f)  // 黄：类别分错

    /**
     * 并行提点云
     *
     * @param mode       PRED=只画预测 / GT=只画金标准 / DIFF=按差异着色
     * @param pred       预测 label，uint8 [D*H*W]
     * @param gt         金标准 label，可为 null（此时 GT/DIFF 模式退化成 PRED）
     * @param organMask  长度 numClasses，true = 显示该器官
     * @param zScale     z 方向物理缩放（meta.json 的 z_scale）
     */
    suspend fun extract(
        mode: CloudMode,
        pred: ByteArray,
        gt: ByteArray?,
        d: Int, h: Int, w: Int,
        numClasses: Int,
        organMask: BooleanArray,
        zScale: Float
    ): FloatArray {
        val hasGt = gt != null && gt.size == pred.size

        // ---- 1. 选定"形状来源"：表面轮廓按哪个 label 算 ----
        // DIFF 模式取并集，这样漏分的地方（pred=0 但 gt≠0）也能画出轮廓
        val shape: ByteArray = when {
            !hasGt -> pred
            mode == CloudMode.PRED -> pred
            mode == CloudMode.GT -> gt!!
            else -> buildUnion(pred, gt!!)
        }

        // ---- 2. 按 Z 切块并行 ----
        val cores = Runtime.getRuntime().availableProcessors().coerceIn(1, 8)
        val chunk = (d + cores - 1) / cores

        return coroutineScope {
            val jobs = (0 until cores).map { ci ->
                val z0 = ci * chunk
                val z1 = minOf((ci + 1) * chunk, d)
                if (z0 >= z1) {
                    async { FloatArray(0) }
                } else {
                    async(Dispatchers.Default) {
                        extractRange(
                            mode, pred, gt, shape,
                            z0, z1, d, h, w,
                            numClasses, organMask, zScale
                        )
                    }
                }
            }
            val pieces = jobs.awaitAll()

            // ---- 3. 拼接（只分配一次）----
            var total = 0
            for (p in pieces) total += p.size
            val out = FloatArray(total)
            var off = 0
            for (p in pieces) {
                p.copyInto(out, off)
                off += p.size
            }
            out
        }
    }

    /** 单段提取：[z0, z1) 范围内的表面点 */
    private fun extractRange(
        mode: CloudMode,
        pred: ByteArray,
        gt: ByteArray?,
        shape: ByteArray,
        z0: Int, z1: Int,
        d: Int, h: Int, w: Int,
        numClasses: Int,
        organMask: BooleanArray,
        zScale: Float
    ): FloatArray {
        val nz = z1 - z0
        // 预估：段体积的 1/7 作为表面点上限
        var cap = (nz * h * w / 7).coerceAtLeast(1 shl 12) * 6
        var buf = FloatArray(cap)
        var n = 0

        val plane = h * w
        val cx = (w - 1) * 0.5f
        val cy = (h - 1) * 0.5f
        val cz = (d - 1) * 0.5f
        val norm = 1.0f / (maxOf(w, h, d) * 0.5f)

        for (z in z0 until z1) {
            val zOff = z * plane
            for (y in 0 until h) {
                val yOff = zOff + y * w
                for (x in 0 until w) {
                    val i = yOff + x
                    val c = shape[i].toInt() and 0xFF
                    if (c == 0 || c >= numClasses || !organMask[c]) continue

                    // 6 邻域表面判定（用 shape，跨块边界也安全，因为 shape 是共享只读）
                    val sv = shape[i]
                    val isSurface =
                        (x == 0 || shape[i - 1] != sv) ||
                        (x == w - 1 || shape[i + 1] != sv) ||
                        (y == 0 || shape[i - w] != sv) ||
                        (y == h - 1 || shape[i + w] != sv) ||
                        (z == 0 || shape[i - plane] != sv) ||
                        (z == d - 1 || shape[i + plane] != sv)

                    if (!isSurface) continue

                    if (n + 6 > buf.size) buf = buf.copyOf(buf.size * 2)

                    buf[n++] = (x - cx) * norm
                    buf[n++] = (y - cy) * norm
                    buf[n++] = (z - cz) * norm * zScale

                    // ---- 着色 ----
                    val col: FloatArray = if (mode == CloudMode.DIFF && gt != null) {
                        val p = pred[i].toInt() and 0xFF
                        val g = gt[i].toInt() and 0xFF
                        when {
                            p == g -> colorOf(c)          // 一致
                            p == 0 -> FN_COLOR            // 漏分
                            g == 0 -> FP_COLOR            // 多分
                            else -> WRONG_COLOR           // 类别错
                        }
                    } else {
                        colorOf(c)
                    }

                    buf[n++] = col[0]
                    buf[n++] = col[1]
                    buf[n++] = col[2]
                }
            }
        }

        return if (n == buf.size) buf else buf.copyOf(n)
    }

    /** DIFF 模式的轮廓来源：pred 优先，pred 为空时用 gt（这样漏分的地方也能画出来） */
    private fun buildUnion(pred: ByteArray, gt: ByteArray): ByteArray {
        val out = ByteArray(pred.size)
        for (i in pred.indices) {
            val p = pred[i]
            out[i] = if (p != 0.toByte()) p else gt[i]
        }
        return out
    }

    private fun colorOf(c: Int): FloatArray =
        ORGAN_COLORS[if (c < ORGAN_COLORS.size) c else 0]

    fun pointCount(vertices: FloatArray): Int = vertices.size / 6

    /** 统计差异点占比，用于状态栏显示 */
    fun diffStats(pred: ByteArray, gt: ByteArray, numClasses: Int): DiffStat {
        var inter = 0L
        var fp = 0L
        var fn = 0L
        var wrong = 0L
        for (i in pred.indices) {
            val p = pred[i].toInt() and 0xFF
            val g = gt[i].toInt() and 0xFF
            if (p == g) {
                if (p != 0) inter++
            } else if (p == 0) {
                fn++
            } else if (g == 0) {
                fp++
            } else {
                wrong++
            }
        }
        return DiffStat(inter, fp, fn, wrong)
    }

    data class DiffStat(val correct: Long, val falsePositive: Long, val falseNegative: Long, val wrongClass: Long) {
        val total: Long get() = correct + falsePositive + falseNegative + wrongClass
        /** 体素级准确率（含背景） */
        val voxelAccuracy: Double
            get() = if (total == 0L) 0.0 else correct.toDouble() / total
    }
}
