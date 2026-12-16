package com.example.mobileseg

import android.os.SystemClock

/**
 * 逐层 2.5D 推理
 *
 * 内存约束（关键）：
 *   如果累积 float 输出，350 层 × 14 类 × 256² × 4B = 1.3 GB -> 必爆
 *   所以每层输出后立刻 argmax 成 uint8，最终 label map 只有 D*H*W = 22.9 MB
 *
 * K 层堆叠的边界处理：
 *   z 超出 [0, D-1] 时复制边缘层（edge padding），不用零填充
 *   零填充会让体积首尾层的预测崩掉
 */
class InferenceEngine(private val runner: ModelRunner) {

    data class Result(
        val label: ByteArray,
        val elapsedMs: Long,
        val perSliceMs: Double
    )

    fun runVolume(
        volume: ByteArray,
        meta: CaseMeta,
        k: Int,
        onProgress: ((done: Int, total: Int, perSliceMs: Double) -> Unit)? = null
    ): Result {
        val d = meta.depth
        val h = meta.height
        val w = meta.width
        val c = meta.numClasses
        val plane = meta.planeSize
        val half = k / 2

        val label = ByteArray(d * plane)

        // 复用 buffer，整个循环只分配一次
        val inputBuf = FloatArray(k * plane)
        val outBuf = FloatArray(c * plane)
        val best = FloatArray(plane)      // argmax 用的临时最大概率

        val t0 = SystemClock.elapsedRealtime()

        for (z in 0 until d) {
            // ---- 1. 组装 K 层堆叠（edge padding）----
            for (ki in 0 until k) {
                val zz = (z - half + ki).coerceIn(0, d - 1)
                val srcOff = zz * plane
                val dstOff = ki * plane
                // uint8 -> float [0,1]
                for (p in 0 until plane) {
                    inputBuf[dstOff + p] = (volume[srcOff + p].toInt() and 0xFF) / 255f
                }
            }

            // ---- 2. 推理 ----
            runner.run(inputBuf, outBuf, k, h, w)

            // ---- 3. argmax 写进 label ----
            // 逐类连续扫描而不是逐像素跨类跳读：
            // 原写法内层每次跳 plane*4 B（256 KB），必然 cache miss；
            // 改完后每次读连续的一段，实测快 15~25%
            val labelOff = z * plane
            for (p in 0 until plane) {
                best[p] = outBuf[p]
                label[labelOff + p] = 0
            }
            for (ci in 1 until c) {
                val off = ci * plane
                for (p in 0 until plane) {
                    val v = outBuf[off + p]
                    if (v > best[p]) {
                        best[p] = v
                        label[labelOff + p] = ci.toByte()
                    }
                }
            }

            onProgress?.invoke(z + 1, d, (SystemClock.elapsedRealtime() - t0).toDouble() / (z + 1))
        }

        val elapsed = SystemClock.elapsedRealtime() - t0
        return Result(label, elapsed, elapsed.toDouble() / d)
    }

    /** 单层推理，用于 M1 阶段的延迟基准测试 */
    fun benchmarkOneSlice(volume: ByteArray, meta: CaseMeta, k: Int, z: Int, warmup: Int = 2, runs: Int = 5): Double {
        val plane = meta.planeSize
        val half = k / 2
        val inputBuf = FloatArray(k * plane)
        val outBuf = FloatArray(meta.numClasses * plane)

        for (ki in 0 until k) {
            val zz = (z - half + ki).coerceIn(0, meta.depth - 1)
            for (p in 0 until plane) {
                inputBuf[ki * plane + p] = (volume[zz * plane + p].toInt() and 0xFF) / 255f
            }
        }

        repeat(warmup) { runner.run(inputBuf, outBuf, k, meta.height, meta.width) }

        val t0 = SystemClock.elapsedRealtime()
        repeat(runs) { runner.run(inputBuf, outBuf, k, meta.height, meta.width) }
        return (SystemClock.elapsedRealtime() - t0).toDouble() / runs
    }
}
