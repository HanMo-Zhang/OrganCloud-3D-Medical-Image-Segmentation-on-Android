package com.example.mobileseg

import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/**
 * 点云渲染器（OpenGL ES 2.0）
 *
 * 顶点格式：每点 6 个 float
 *      [x, y, z, r, g, b]
 *   坐标已经在 PointCloudExtractor 里归一化到 [-1,1]，且 z 按物理比例拉伸。
 *
 * 关键点：
 *   1. 开 GL_DEPTH_TEST —— 否则背后的器官会透过前面显示，画面糊成一团
 *   2. 圆盘点 —— fragment shader 里 discard 掉方形四角，观感提升明显
 *   3. VBO 只在点云变化时上传，不每帧传
 */
class PointCloudRenderer : GLSurfaceView.Renderer {

    // ---- 由外部线程设置的状态（volatile 保证可见性）----
    @Volatile private var pendingVertices: FloatArray? = null
    @Volatile var rotX: Float = 20f
    @Volatile var rotY: Float = -30f
    @Volatile var zoom: Float = 2.2f
    @Volatile var pointSize: Float = 3.0f

    // ---- GL 资源 ----
    private var program = 0
    private var aPos = 0
    private var aColor = 0
    private var uMVP = 0
    private var uPointSize = 0

    private var vbo = IntArray(1)
    private var vboCapacityFloats = 0
    private var pointCount = 0
    private var buffer: FloatBuffer? = null

    // ---- 矩阵 ----
    private val projection = FloatArray(16)
    private val view = FloatArray(16)
    private val model = FloatArray(16)
    private val mvp = FloatArray(16)

    /** UI 线程调用：提交新的点云（vertices 为空表示清空） */
    fun setPointCloud(vertices: FloatArray) {
        pendingVertices = vertices
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0.06f, 0.06f, 0.08f, 1f)
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
        GLES20.glEnable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)

        program = buildProgram(VERTEX_SHADER, FRAGMENT_SHADER)
        aPos = GLES20.glGetAttribLocation(program, "aPos")
        aColor = GLES20.glGetAttribLocation(program, "aColor")
        uMVP = GLES20.glGetUniformLocation(program, "uMVP")
        uPointSize = GLES20.glGetUniformLocation(program, "uPointSize")

        GLES20.glGenBuffers(1, vbo, 0)
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES20.glViewport(0, 0, width, height)
        val aspect = width.toFloat() / height.toFloat()
        Matrix.perspectiveM(projection, 0, 45f, aspect, 0.1f, 100f)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)

        // ---- 上传待处理的点云 ----
        pendingVertices?.let { verts ->
            pendingVertices = null
            uploadVertices(verts)
        }

        if (pointCount == 0) return

        // ---- 相机：绕原点旋转 + 缩放 ----
        Matrix.setIdentityM(view, 0)
        Matrix.translateM(view, 0, 0f, 0f, -zoom)
        Matrix.rotateM(view, 0, rotX, 1f, 0f, 0f)
        Matrix.rotateM(view, 0, rotY, 0f, 1f, 0f)

        Matrix.setIdentityM(model, 0)
        Matrix.multiplyMM(mvp, 0, view, 0, model, 0)
        Matrix.multiplyMM(mvp, 0, projection, 0, mvp, 0)

        GLES20.glUseProgram(program)
        GLES20.glUniformMatrix4fv(uMVP, 1, false, mvp, 0)
        GLES20.glUniform1f(uPointSize, pointSize)

        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vbo[0])
        val stride = 6 * 4

        GLES20.glEnableVertexAttribArray(aPos)
        GLES20.glVertexAttribPointer(aPos, 3, GLES20.GL_FLOAT, false, stride, 0)

        GLES20.glEnableVertexAttribArray(aColor)
        GLES20.glVertexAttribPointer(aColor, 3, GLES20.GL_FLOAT, false, stride, 3 * 4)

        GLES20.glDrawArrays(GLES20.GL_POINTS, 0, pointCount)

        GLES20.glDisableVertexAttribArray(aPos)
        GLES20.glDisableVertexAttribArray(aColor)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
    }

    private fun uploadVertices(verts: FloatArray) {
        pointCount = verts.size / 6
        if (verts.isEmpty()) return

        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vbo[0])

        val need = verts.size
        if (buffer == null || need > vboCapacityFloats) {
            // 重新分配：直接 glBufferData 一次，比 glBufferSubData 简单
            val bb = ByteBuffer.allocateDirect(need * 4).order(ByteOrder.nativeOrder())
            buffer = bb.asFloatBuffer()
            vboCapacityFloats = need
            buffer!!.put(verts).position(0)
            GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, need * 4, buffer, GLES20.GL_DYNAMIC_DRAW)
        } else {
            buffer!!.position(0)
            buffer!!.put(verts).position(0)
            GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, need * 4, buffer, GLES20.GL_DYNAMIC_DRAW)
        }
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
    }

    // ------------------------------------------------------------------
    private fun buildProgram(vs: String, fs: String): Int {
        val v = compile(GLES20.GL_VERTEX_SHADER, vs)
        val f = compile(GLES20.GL_FRAGMENT_SHADER, fs)
        val p = GLES20.glCreateProgram()
        GLES20.glAttachShader(p, v)
        GLES20.glAttachShader(p, f)
        GLES20.glLinkProgram(p)
        val status = IntArray(1)
        GLES20.glGetProgramiv(p, GLES20.GL_LINK_STATUS, status, 0)
        if (status[0] == 0) {
            throw RuntimeException("链接 shader 失败: ${GLES20.glGetProgramInfoLog(p)}")
        }
        GLES20.glDeleteShader(v)
        GLES20.glDeleteShader(f)
        return p
    }

    private fun compile(type: Int, src: String): Int {
        val s = GLES20.glCreateShader(type)
        GLES20.glShaderSource(s, src)
        GLES20.glCompileShader(s)
        val status = IntArray(1)
        GLES20.glGetShaderiv(s, GLES20.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            throw RuntimeException("编译 shader 失败: ${GLES20.glGetShaderInfoLog(s)}\n$src")
        }
        return s
    }

    companion object {
        // 顶点着色器：额外算一个全局方向光系数，让整个点云有上下明暗
        private const val VERTEX_SHADER = """
            uniform mat4 uMVP;
            uniform float uPointSize;
            attribute vec3 aPos;
            attribute vec3 aColor;
            varying vec3 vColor;

            void main() {
                gl_Position = uMVP * vec4(aPos, 1.0);
                gl_PointSize = uPointSize;

                // 全局方向光：上方亮、下方暗，制造体积感
                float shade = 0.62 + 0.38 * (aPos.y * 0.5 + 0.5);
                vColor = aColor * shade;
            }
        """

        // 片元着色器：把每个点当成一个球，用圆盘坐标反推法线做 Lambert + 高光
        // 这是点云渲染的经典技巧（splatting with spherical normals），
        // 不需要额外的法线数据，观感从"扁平方块"变成"立体小圆球"
        private const val FRAGMENT_SHADER = """
            precision mediump float;
            varying vec3 vColor;

            void main() {
                vec2 d = gl_PointCoord - vec2(0.5);
                float r2 = dot(d, d);
                if (r2 > 0.25) discard;

                // 球面法线：圆心处朝屏幕外，边缘处朝侧向
                vec3 n = vec3(d.x * 2.0, -d.y * 2.0, sqrt(max(1.0 - r2 * 4.0, 0.0)));

                // 主光：左上前方
                vec3 L = normalize(vec3(-0.35, -0.45, 0.82));
                float diff = max(dot(n, L), 0.0);

                // 高光（Blinn-Phong）
                vec3 H = normalize(L + vec3(0.0, 0.0, 1.0));
                float spec = pow(max(dot(n, H), 0.0), 22.0);

                vec3 color = vColor * (0.42 + 0.72 * diff) + vec3(0.42 * spec);
                gl_FragColor = vec4(color, 1.0);
            }
        """
    }
}
