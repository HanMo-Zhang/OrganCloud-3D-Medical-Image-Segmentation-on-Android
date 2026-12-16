package com.example.mobileseg

import android.content.Context
import android.opengl.GLSurfaceView
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import kotlin.math.abs

/**
 * 承载点云渲染的 GLSurfaceView，处理手势：
 *   单指拖动 -> 旋转
 *   双指捏合 -> 缩放
 *
 * 注意 @JvmOverloads：在 XML 布局里使用自定义 View 时，
 * LayoutInflater 会去找 (Context, AttributeSet) 构造函数，
 * 只写 (Context) 会抛 NoSuchMethodException 直接崩溃。
 */
class CloudGLSurfaceView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : GLSurfaceView(context, attrs) {

    private val renderer = PointCloudRenderer()
    private val scaleDetector: ScaleGestureDetector

    private var lastX = 0f
    private var lastY = 0f
    private var dragging = false

    init {
        setEGLContextClientVersion(2)
        setRenderer(renderer)
        // 只在画面变化时重绘，省电
        renderMode = RENDERMODE_WHEN_DIRTY

        scaleDetector = ScaleGestureDetector(context,
            object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    renderer.zoom = (renderer.zoom / detector.scaleFactor)
                        .coerceIn(MIN_ZOOM, MAX_ZOOM)
                    // 拉得越近，点画得越大，避免"近处一坨"
                    renderer.pointSize = (2.0f + 14f / renderer.zoom).coerceIn(1.5f, 12f)
                    requestRender()
                    return true
                }
            })
    }

    fun setPointCloud(vertices: FloatArray) {
        renderer.setPointCloud(vertices)
        requestRender()
    }

    fun setPointSize(size: Float) {
        renderer.pointSize = size
        requestRender()
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        scaleDetector.onTouchEvent(e)

        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                lastX = e.x
                lastY = e.y
                dragging = true
            }
            MotionEvent.ACTION_MOVE -> {
                if (dragging && !scaleDetector.isInProgress && e.pointerCount == 1) {
                    val dx = e.x - lastX
                    val dy = e.y - lastY
                    if (abs(dx) > 0.5f || abs(dy) > 0.5f) {
                        renderer.rotY += dx * 0.4f
                        renderer.rotX += dy * 0.4f
                        // 限制俯仰角，避免翻过头看不出方向
                        renderer.rotX = renderer.rotX.coerceIn(-89f, 89f)
                        lastX = e.x
                        lastY = e.y
                        requestRender()
                    }
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> dragging = false
        }
        return true
    }

    companion object {
        private const val MIN_ZOOM = 0.8f
        private const val MAX_ZOOM = 8.0f
    }
}
