package com.example.mobileseg

import android.app.AlertDialog
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.example.mobileseg.databinding.ActivityMainBinding
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

/**
 * 主流程：
 *   导入模型 -> 导入数据 -> 选病例 -> 推理（逐层 2.5D）-> 提点云 -> 3D 渲染
 *
 * 用系统文件选择器（SAF）导入，不需要任何存储权限：
 *   - 导入模型：选一个 .onnx 文件，复制到 files/models/CMUNeXt.onnx
 *   - 导入数据：选 dataset_phone 目录，复制到 files/dataset_phone/
 */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var volumeLoader: VolumeLoader

    // 懒加载：模型 12.7 MB，首次推理时再初始化
    private var modelRunner: ModelRunner? = null
    private var engine: InferenceEngine? = null

    private var cases: List<String> = emptyList()
    private var currentMeta: CaseMeta? = null
    private var currentVolume: ByteArray? = null
    private var currentLabel: ByteArray? = null

    /** 可用模型列表（内置 + 用户导入） */
    private var models: List<ModelEntry> = emptyList()

    /** 当前选中的模型名 */
    private var currentModelName: String = ModelRunner.defaultModelName()

    /** 金标准（从 label.bin 读），没有 GT 时为 null */
    private var currentGt: ByteArray? = null

    /** 当前点云显示模式：预测 / 金标准 / 差异 */
    private var cloudMode = PointCloudExtractor.CloudMode.PRED

    /** 器官显示开关，index 0 = 背景（永远关闭） */
    private var organMask: BooleanArray? = null

    /** 逐类 Dice（有 GT 时才算，否则为 null） */
    private var diceScores: FloatArray? = null

    private var busy = false

    // ==================================================================
    // 文件选择器（必须作为属性初始化，不能在 onCreate 里注册）
    // ==================================================================
    private val importModelLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? -> uri?.let { doImportModel(it) } }

    private val importDataLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocumentTree()
    ) { uri: Uri? -> uri?.let { doImportData(it) } }

    // ==================================================================
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        volumeLoader = VolumeLoader(this)

        // 预建目录
        File(getExternalFilesDir(null), "models").mkdirs()
        File(getExternalFilesDir(null), "dataset_phone").mkdirs()

        refreshImportStatus()
        refreshModels()
        refreshCases()

        binding.spinnerModel.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: android.view.View?, position: Int, id: Long) {
                val m = models.getOrNull(position) ?: return
                if (m.name != currentModelName) {
                    currentModelName = m.name
                    resetEngine()
                    updateStatus("已切换到 ${m.name}", "${"%.1f".format(m.sizeMB)} MB，下次推理生效")
                }
            }

            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }

        binding.btnRun.setOnClickListener { startPipeline() }
        binding.btnOrgans.setOnClickListener { showOrganDialog() }
        binding.btnMode.setOnClickListener { cycleMode() }

        binding.btnImportModel.setOnClickListener {
            // 用 */* 而不是 application/octet-stream：
            // 有些文件管理器会把 .onnx 归成别的 MIME，限定太死会选不到
            importModelLauncher.launch(arrayOf("*/*"))
        }
        binding.btnImportData.setOnClickListener {
            importDataLauncher.launch(null)
        }

        updateStatus("就绪", "")
    }

    override fun onDestroy() {
        super.onDestroy()
        modelRunner?.close()
    }

    // ==================================================================
    // 导入模型
    // ==================================================================
    private fun doImportModel(uri: Uri) {
        if (busy) { toast("正在处理中"); return }
        busy = true
        setUIBusy(true)
        updateStatus("导入模型 ...", "正在复制文件")

        lifecycleScope.launch {
            val r = withContext(Dispatchers.IO) {
                Importer.importModel(applicationContext, uri)
            }
            if (r.ok) {
                // 重置已加载的模型，下次推理会读新文件
                resetEngine()
                refreshModels()
                refreshImportStatus()
                updateStatus("模型已导入：${r.message}", "在模型下拉框里选它，点「推理」生效")
                binding.tvHint.text = "① 选模型\n② 选病例\n③ 点「推理」生成点云"
            } else {
                updateStatus("导入模型失败", r.message)
                showErrorDialog("导入模型失败", r.message, r.detail)
            }
            busy = false
            setUIBusy(false)
        }
    }

    // ==================================================================
    // 导入数据
    // ==================================================================
    private fun doImportData(uri: Uri) {
        if (busy) { toast("正在处理中"); return }
        busy = true
        setUIBusy(true)

        lifecycleScope.launch {
            updateStatus("扫描目录 ...", "")
            // 只探测，不复制
            val singleName = withContext(Dispatchers.IO) {
                Importer.probeSingleCase(applicationContext, uri)
            }
            busy = false
            setUIBusy(false)

            if (singleName != null) {
                // 单个病例目录：让用户决定怎么处理已有的
                AlertDialog.Builder(this@MainActivity)
                    .setTitle("导入病例 $singleName")
                    .setMessage(
                        "当前已有 ${Importer.datasetStatus(this@MainActivity)}\n\n" +
                                "要如何处理其他病例？"
                    )
                    .setPositiveButton("仅保留这一个") { _, _ ->
                        runImport(uri, clearOthers = true)
                    }
                    .setNeutralButton("添加到现有") { _, _ ->
                        runImport(uri, clearOthers = false)
                    }
                    .setNegativeButton("取消", null)
                    .show()
            } else {
                // 整个数据集目录：清空重导（这个行为在 Importer 内部处理）
                runImport(uri, clearOthers = false)
            }
        }
    }

    private fun runImport(uri: Uri, clearOthers: Boolean) {
        if (busy) { toast("正在处理中"); return }
        busy = true
        setUIBusy(true)

        lifecycleScope.launch {
            val r = withContext(Dispatchers.IO) {
                Importer.importDataset(applicationContext, uri, clearOthers) { msg ->
                    runOnUiThread { updateStatus(msg, "") }
                }
            }
            if (r.ok) {
                refreshImportStatus()
                refreshCases()
                val n = binding.spinnerCase.adapter?.count ?: 0
                if (n > 0) {
                    binding.tvHint.text = "① 导入模型\n② 导入数据 (已完成)\n③ 点「推理」生成点云"
                    updateStatus("数据已导入：${r.message}", "${r.detail}，当前共 $n 个病例")
                } else {
                    updateStatus("数据已导入：${r.message}", "但没找到有效病例")
                }
            } else {
                updateStatus("导入数据失败：${r.message}", "")
                showErrorDialog("导入数据失败", r.message, r.detail)
            }
            busy = false
            setUIBusy(false)
        }
    }

    /** 把详细诊断信息弹出来，方便定位问题 */
    private fun showErrorDialog(title: String, msg: String, detail: String) {
        val text = buildString {
            appendLine(msg)
            if (detail.isNotBlank()) {
                appendLine()
                appendLine("—— 详细 ——")
                append(detail)
            }
        }
        AlertDialog.Builder(this)
            .setTitle(title)
            .setMessage(text)
            .setPositiveButton("知道了", null)
            .show()
    }

    // ==================================================================
    // 模型列表
    // ==================================================================
    private fun refreshModels() {
        models = ModelRunner.listModels(this)
        binding.spinnerModel.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item,
            models.map { it.displayName }
        )
        // 恢复选中项
        val idx = models.indexOfFirst { it.name == currentModelName }
        if (idx >= 0) {
            binding.spinnerModel.setSelection(idx)
        } else {
            currentModelName = models.firstOrNull()?.name ?: ModelRunner.defaultModelName()
            binding.spinnerModel.setSelection(0)
        }
    }

    /** 释放已加载的模型，下次推理会重新建 session */
    private fun resetEngine() {
        try { modelRunner?.close() } catch (_: Exception) {}
        modelRunner = null
        engine = null
    }

    // ==================================================================
    // 病例列表
    // ==================================================================
    private fun refreshCases() {
        cases = volumeLoader.listCases()

        if (cases.isEmpty()) {
            binding.spinnerCase.adapter = null
            binding.btnRun.isEnabled = false
            return
        }

        // 内置病例加 [内置] 标记；startPipeline 用 selectedItemPosition 取真实病例名
        val labels = cases.map { c ->
            if (volumeLoader.isBuiltIn(c)) "$c  [内置]" else c
        }
        val adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item, labels
        )
        binding.spinnerCase.adapter = adapter
        binding.btnRun.isEnabled = true
    }

    // ==================================================================
    // 主流程：推理
    // ==================================================================
    private fun startPipeline() {
        if (busy) { toast("正在运行中"); return }
        val case = cases.getOrNull(binding.spinnerCase.selectedItemPosition)
        if (case == null) {
            toast("请先导入数据")
            return
        }

        busy = true
        setUIBusy(true)
        showProgress(0, 100)
        binding.tvHint.text = ""

        lifecycleScope.launch {
            try {
                // ---------- 1. 加载数据 ----------
                updateStatus("读取 $case ...", "")
                val meta = withContext(Dispatchers.IO) {
                    val m = volumeLoader.loadMeta(case)
                    val v = volumeLoader.loadVolume(case, m)
                    Pair(m, v)
                }
                val (m, vol) = meta
                currentMeta = m
                if (organMask == null || organMask!!.size != m.numClasses) {
                    organMask = BooleanArray(m.numClasses) { it != 0 }
                }

                updateStatus(
                    "已加载 $case",
                    "深度=${m.depth}  尺寸=${m.height}x${m.width}  类别=${m.numClasses}  zScale=${m.zScale}"
                )

                // ---------- 2. 初始化模型 ----------
                if (engine == null) {
                    updateStatus("加载模型 $currentModelName ...", "从 files/models/ 或 assets 读取")
                    withContext(Dispatchers.Default) {
                        val runner = ModelRunner(applicationContext, currentModelName)
                        modelRunner = runner
                        engine = InferenceEngine(runner)
                    }
                    val r = modelRunner!!
                    updateStatus(
                        "模型已加载：${r.modelName}",
                        "K=${r.k}  类别=${r.numClasses}  ${r.sourceDescription()}"
                    )
                }
                val eng = engine!!
                val runner = modelRunner!!
                val k = runner.k           // K 从模型的 ONNX shape 读，不硬编码

                // ---------- 3. 单层基准 ----------
                updateStatus("单层延迟测试 ...", "")
                val perSlice = withContext(Dispatchers.Default) {
                    eng.benchmarkOneSlice(vol, m, k, z = m.depth / 2, warmup = 2, runs = 3)
                }
                updateStatus(
                    "单层延迟 ≈ ${"%.1f".format(perSlice)} ms",
                    "预估全卷 ${m.depth} 层 ≈ ${"%.1f".format(perSlice * m.depth / 1000)} 秒"
                )

                // ---------- 4. 全卷推理 ----------
                updateStatus("逐层推理中 ...", "")
                var lastUpdate = 0L
                val result = withContext(Dispatchers.Default) {
                    eng.runVolume(vol, m, k) { done, total, ms ->
                        val now = SystemClock.elapsedRealtime()
                        if (now - lastUpdate > 150 || done == total) {
                            lastUpdate = now
                            runOnUiThread {
                                showProgress(done, total)
                                binding.tvStatus.text = buildStatus(
                                    "推理中 $done / $total",
                                    "单层 ${"%.1f".format(ms)} ms   剩余 ≈ ${"%.0f".format((total - done) * ms / 1000)} 秒"
                                )
                            }
                        }
                    }
                }
                currentVolume = vol
                currentLabel = result.label

                updateStatus(
                    "推理完成  ${"%.1f".format(result.elapsedMs / 1000.0)} 秒",
                    "单层平均 ${"%.1f".format(result.perSliceMs)} ms  |  ${m.depth} 层"
                )

                // ---------- 5. 有 GT 就算 Dice（没有也能正常跑）----------
                var meanDice = Float.NaN
                var diffText = ""
                val (gt, gtReason) = withContext(Dispatchers.IO) {
                    volumeLoader.loadLabelChecked(case, m)
                }

                if (gt != null) {
                    currentGt = gt
                    updateStatus("计算 Dice ...", "")
                    val dice = withContext(Dispatchers.Default) {
                        computeDice(result.label, gt, m.numClasses)
                    }
                    diceScores = dice
                    val fg = dice.drop(1).filter { !it.isNaN() }
                    if (fg.isNotEmpty()) meanDice = fg.average().toFloat()

                    val st = withContext(Dispatchers.Default) {
                        PointCloudExtractor.diffStats(result.label, gt, m.numClasses)
                    }
                    diffText = "准确率 ${"%.2f".format(st.voxelAccuracy * 100)}%  " +
                            "多分 ${"%,d".format(st.falsePositive)}  " +
                            "漏分 ${"%,d".format(st.falseNegative)}"

                    binding.btnMode.isEnabled = true
                } else {
                    // 没有 GT：照常推理和渲染，只是不给 Dice、不给模式切换
                    currentGt = null
                    diceScores = null
                    binding.btnMode.isEnabled = false
                    diffText = "不使用金标准：$gtReason"
                }

                // 换病例后回到预测模式
                cloudMode = PointCloudExtractor.CloudMode.PRED
                binding.btnMode.text = "模式: ${cloudMode.label}"

                // ---------- 6. 提点云（并行）----------
                updateStatus("提取表面点云 ...", "")
                val t0 = SystemClock.elapsedRealtime()
                val vertices = PointCloudExtractor.extract(
                    cloudMode, result.label, currentGt,
                    m.depth, m.height, m.width,
                    m.numClasses, organMask!!, m.zScale
                )
                val tPc = SystemClock.elapsedRealtime() - t0
                val nPts = PointCloudExtractor.pointCount(vertices)

                // ---------- 7. 渲染 ----------
                binding.glView.setPointCloud(vertices)
                binding.tvHint.visibility = android.view.View.GONE
                binding.btnOrgans.isEnabled = true

                val diceText = if (meanDice.isNaN()) "无 GT，不算 Dice"
                else "平均 Dice: ${"%.4f".format(meanDice)}"
                val line2 = buildStatus(
                    diceText,
                    diffText,
                    "点云 ${"%,d".format(nPts)} 点 (${tPc} ms) | 单指旋转 双指缩放"
                )
                updateStatus("推理完成 ${"%.1f".format(result.elapsedMs / 1000.0)} 秒", line2)
                showProgress(0, 0)

            } catch (e: Exception) {
                e.printStackTrace()
                val raw = e.message ?: ""
                // 把 ORT 的英文报错翻译成能看懂的原因
                val hint = when {
                    raw.contains("INVALID_PROTOBUF", true) ||
                            raw.contains("protobuf parsing failed", true) ->
                        "模型文件损坏（拷贝 / 下载中断）\n" +
                                "请重新导出或重新拷贝这个 .onnx\n" +
                                "（完整文件应该是几百 MB，不是二十几 MB）"

                    raw.contains("NOT_IMPLEMENTED", true) ->
                        "模型里有 ONNX Runtime 不支持的算子\n" + raw.take(160)

                    raw.contains("NOT_FOUND", true) || raw.contains("Invalid input name", true) ->
                        "模型输入/输出名不匹配\n需要 input: (1,K,H,W) 和 logits: (1,C,H,W)"

                    raw.contains("out of memory", true) || e is OutOfMemoryError ->
                        "内存不足，换个体积小一点的模型（CMUNeXt 最小）"

                    else -> raw.take(200)
                }
                updateStatus("运行出错：${e.javaClass.simpleName}", hint)
                showErrorDialog("推理失败", e.javaClass.simpleName, hint)
                showProgress(0, 0)
            } finally {
                busy = false
                setUIBusy(false)
            }
        }
    }

    // ==================================================================
    // 器官筛选（自定义布局：顶部全选/取消全选 + 可滚动勾选列表 + 逐类 Dice）
    // ==================================================================
    private fun showOrganDialog() {
        val meta = currentMeta ?: return
        val mask = organMask ?: return
        if (currentLabel == null) return

        val names = PointCloudExtractor.ORGAN_NAMES
        val dice = diceScores
        val density = resources.displayMetrics.density
        val pad = (12 * density).toInt()

        // ---------- 根容器 ----------
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, 0)
        }

        // ---------- 顶部：全选 / 取消全选 ----------
        val btnRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
        }
        val btnSelectAll = Button(this).apply { text = "全选" }
        val btnClearAll = Button(this).apply { text = "取消全选" }
        btnRow.addView(btnSelectAll, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        btnRow.addView(btnClearAll, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        root.addView(btnRow)

        // ---------- 中间：可滚动的勾选列表 ----------
        val scroll = ScrollView(this)
        val listLayout = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val boxes = ArrayList<CheckBox>(meta.numClasses - 1)

        for (idx in 1 until meta.numClasses) {
            val nm = if (idx < names.size) names[idx] else "class_$idx"
            val dv = if (dice != null && idx < dice.size && !dice[idx].isNaN())
                "    Dice ${"%.3f".format(dice[idx])}" else ""

            val cb = CheckBox(this).apply {
                text = "$nm  ($idx)$dv"
                isChecked = mask[idx]
                textSize = 15f
                setPadding(0, (4 * density).toInt(), 0, (4 * density).toInt())
            }
            boxes.add(cb)
            listLayout.addView(cb)
        }

        scroll.addView(listLayout)
        root.addView(scroll, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f
        ))

        // ---------- 全选 / 取消全选 的行为 ----------
        btnSelectAll.setOnClickListener { boxes.forEach { it.isChecked = true } }
        btnClearAll.setOnClickListener { boxes.forEach { it.isChecked = false } }

        // ---------- 对话框 ----------
        val dialog = AlertDialog.Builder(this)
            .setTitle(if (dice != null) "器官筛选 / Dice" else "选择要显示的器官")
            .setView(root)
            .setPositiveButton("应用") { _, _ ->
                for (i in boxes.indices) {
                    mask[i + 1] = boxes[i].isChecked
                }
                rebuildPointCloud()
            }
            .setNegativeButton("取消", null)
            .create()

        // 固定尺寸，否则 13 项会撑满屏幕且 ScrollView 不生效
        dialog.setOnShowListener {
            val dm = resources.displayMetrics
            dialog.window?.setLayout(
                (dm.widthPixels * 0.92).toInt(),
                (dm.heightPixels * 0.75).toInt()
            )
        }
        dialog.show()
    }

    // ==================================================================
    // 逐类 Dice（累积统计法，避免逐图平均被小器官拉爆）
    // ==================================================================
    private fun computeDice(pred: ByteArray, gt: ByteArray, numClasses: Int): FloatArray {
        val inter = LongArray(numClasses)
        val gtSum = LongArray(numClasses)
        val predSum = LongArray(numClasses)

        for (i in pred.indices) {
            val p = pred[i].toInt() and 0xFF
            val g = gt[i].toInt() and 0xFF
            if (p < numClasses) predSum[p]++
            if (g < numClasses) gtSum[g]++
            if (p == g && p < numClasses) inter[p]++
        }

        return FloatArray(numClasses) { c ->
            val denom = gtSum[c] + predSum[c]
            if (denom == 0L) Float.NaN
            else (2.0 * inter[c] / denom).toFloat()
        }
    }

    // ==================================================================
    // 显示模式切换：预测 -> 金标准 -> 差异 -> 预测 ...
    // ==================================================================
    private fun cycleMode() {
        if (currentGt == null) {
            AlertDialog.Builder(this)
                .setTitle("无法切换")
                .setMessage(
                    "当前病例没有金标准（label.bin），只能用「预测」模式。\n\n" +
                            "推理、点云渲染、器官筛选都不受影响。"
                )
                .setPositiveButton("知道了", null)
                .show()
            return
        }
        cloudMode = when (cloudMode) {
            PointCloudExtractor.CloudMode.PRED -> PointCloudExtractor.CloudMode.GT
            PointCloudExtractor.CloudMode.GT -> PointCloudExtractor.CloudMode.DIFF
            PointCloudExtractor.CloudMode.DIFF -> PointCloudExtractor.CloudMode.PRED
        }
        binding.btnMode.text = "模式: ${cloudMode.label}"
        rebuildPointCloud()
    }

    private fun rebuildPointCloud() {
        val meta = currentMeta ?: return
        val label = currentLabel ?: return
        val mask = organMask ?: return

        // 防御：没有 GT 却停在 GT/DIFF 模式时，自动退回预测模式
        if (currentGt == null && cloudMode != PointCloudExtractor.CloudMode.PRED) {
            cloudMode = PointCloudExtractor.CloudMode.PRED
            binding.btnMode.text = "模式: ${cloudMode.label}"
            toast("没有金标准，已切回预测模式")
        }

        lifecycleScope.launch {
            val t0 = SystemClock.elapsedRealtime()
            val verts = PointCloudExtractor.extract(
                cloudMode, label, currentGt,
                meta.depth, meta.height, meta.width,
                meta.numClasses, mask, meta.zScale
            )
            val n = PointCloudExtractor.pointCount(verts)
            val ms = SystemClock.elapsedRealtime() - t0

            if (n == 0) {
                binding.glView.setPointCloud(FloatArray(0))
                binding.tvHint.visibility = android.view.View.VISIBLE
                binding.tvHint.text = "当前筛选下没有可见器官"
                updateStatus("点云为空", "请至少勾选一个器官")
            } else {
                binding.glView.setPointCloud(verts)
                binding.tvHint.visibility = android.view.View.GONE

                val legend = when (cloudMode) {
                    PointCloudExtractor.CloudMode.PRED ->
                        "模型预测结果 | 单指旋转 双指缩放"
                    PointCloudExtractor.CloudMode.GT ->
                        "金标准标注（GT）| 单指旋转 双指缩放"
                    PointCloudExtractor.CloudMode.DIFF ->
                        "红=多分  蓝=漏分  黄=类别错  其余=正确"
                }
                updateStatus(
                    "[${cloudMode.label}] ${"%,d".format(n)} 点  (${ms} ms)",
                    legend
                )
            }
        }
    }

    // ==================================================================
    // UI 辅助
    // ==================================================================
    private fun refreshImportStatus() {
        val m = Importer.modelStatus(this)
        val d = Importer.datasetStatus(this)
        binding.tvImportStatus.text = "模型: $m    数据: $d"
    }

    private fun setUIBusy(b: Boolean) {
        binding.btnRun.isEnabled = !b && cases.isNotEmpty()
        binding.spinnerCase.isEnabled = !b
        binding.spinnerModel.isEnabled = !b
        binding.btnImportModel.isEnabled = !b
        binding.btnImportData.isEnabled = !b
        if (b) {
            binding.btnOrgans.isEnabled = false
            binding.btnMode.isEnabled = false
        }
        // 不 busy 时 btnMode 的启用状态由 startPipeline 控制（取决于有没有 GT）
    }

    private fun showProgress(done: Int, total: Int) {
        if (total <= 0) {
            binding.progressBar.visibility = android.view.View.GONE
        } else {
            binding.progressBar.visibility = android.view.View.VISIBLE
            binding.progressBar.max = total
            binding.progressBar.progress = done
        }
    }

    private fun updateStatus(line1: String, line2: String) {
        runOnUiThread { binding.tvStatus.text = buildStatus(line1, line2) }
    }

    private fun buildStatus(vararg lines: String): String =
        lines.filter { it.isNotBlank() }.joinToString("\n")

    private fun toast(msg: String) {
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    }

    companion object {
        // K（2.5D 层数）现在从模型的 ONNX 输入 shape 里读（ModelRunner.k），
        // 不再硬编码 —— UNetplus 的 K=3 也能自动适配。
    }
}
