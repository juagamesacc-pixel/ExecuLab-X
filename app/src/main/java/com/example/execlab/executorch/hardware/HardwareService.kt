package com.example.execlab.executorch.hardware

import android.app.ActivityManager
import android.content.Context
import android.content.pm.FeatureInfo
import android.content.pm.PackageManager
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.GLES20
import android.os.Build
import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.runtime.BurnNativeBridge
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import java.io.File

data class ThermalReading(
  val zoneName: String,
  val celsius: Double,
)

data class BackendCapability(
  val backend: BackendType,
  val hardwarePresent: Boolean,
  val runtimeDelegateCompiledIn: Boolean,
  val note: String,
)

data class HardwareProfile(
  val deviceModel: String,
  val manufacturer: String,
  val androidVersion: String,
  val apiLevel: Int,
  val primaryAbi: String,
  val supportedAbis: List<String>,
  val cpuHardware: String,
  val cpuCores: Int,
  val cpuFeatures: List<String>,
  val gpuRenderer: String,
  val gpuVendor: String,
  val glesVersion: String,
  val vulkanSupported: Boolean,
  val vulkanLevel: Int,
  val vulkanVersionString: String,
  val vulkanComputeSupported: Boolean,
  val burnNativeLoaded: Boolean,
  val burnVulkanReady: Boolean,
  val totalRamMb: Long,
  val availableRamMb: Long,
  val lowMemory: Boolean,
  val thermalReadings: List<ThermalReading>,
  val availableBackends: List<BackendCapability>,
  val compatibilityMatrix: Map<String, String>,
  val capturedAtMs: Long = System.currentTimeMillis(),
)

class HardwareService(
  private val context: Context,
  private val eventBus: ApplicationEventBus,
) {
  private val _hardwareProfile = MutableStateFlow<HardwareProfile?>(null)
  val hardwareProfile: StateFlow<HardwareProfile?> = _hardwareProfile.asStateFlow()

  suspend fun inspectHardware(
    source: EventSource = EventSource.SYSTEM,
    preferVulkan: Boolean = true,
  ): HardwareProfile =
    withContext(Dispatchers.IO) {
      val pm = context.packageManager
      val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
      val memInfo = ActivityManager.MemoryInfo()
      am.getMemoryInfo(memInfo)

      val cpuInfo = readCpuInfo()
      val gpuInfo = readGpuInfo()
      val vulkanInfo = readVulkanInfo(pm)
      val thermals = readThermals()
      val burnProbe = BurnNativeBridge.probeRuntime(preferVulkan = preferVulkan)

      val backends = listOf(
        BackendCapability(
          backend = BackendType.VULKAN,
          hardwarePresent = vulkanInfo.supported,
          runtimeDelegateCompiledIn = burnProbe.nativeLoaded && burnProbe.vulkanWgpuReady,
          note = when {
            !vulkanInfo.supported -> "Vulkan hardware feature not reported by device PackageManager"
            burnProbe.nativeLoaded && burnProbe.vulkanWgpuReady ->
              "Burn WGPU Vulkan ${vulkanInfo.versionString} active on arm64-v8a GPU (used whenever Vulkan switch is ON)"
            else ->
              "Vulkan ${vulkanInfo.versionString} hardware ready; native libburn_lab.so not packaged in this local build (built in CI)"
          },
        ),
        BackendCapability(
          backend = BackendType.XNNPACK,
          hardwarePresent = true,
          runtimeDelegateCompiledIn = true,
          note = if (burnProbe.nativeLoaded) {
            "XNNPACK & Burn Flex pure-Rust CPU path active when Vulkan switch is OFF or unavailable"
          } else {
            "XNNPACK CPU / Kotlin vectorized math fallback active"
          },
        ),
        BackendCapability(
          backend = BackendType.CPU_REFERENCE,
          hardwarePresent = true,
          runtimeDelegateCompiledIn = true,
          note = "Portable arm64 CPU reference backend always available",
        ),
      )

      val matrix = mapOf(
        "Target ABI" to "arm64-v8a only (64-bit ARM)",
        "ML Engine" to "Rust Burn 0.22 (wgpu Vulkan + flex CPU) & XNNPACK",
        "libburn_lab.so" to if (burnProbe.nativeLoaded) "Loaded (${burnProbe.activeBackend})" else "Fallback (CI builds native .so)",
        "Chaquopy Python" to "17.2.0 • Python 3.11 + NumPy (arm64-v8a)",
        "Tunnel Binary" to "libcloudflared.so (TryCloudflare arm64 quick tunnel)",
        "minSdk / targetSdk" to "24 / 36",
        "Device Primary ABI" to (Build.SUPPORTED_ABIS.firstOrNull() ?: "unknown"),
      )

      val profile = HardwareProfile(
        deviceModel = "${Build.MANUFACTURER} ${Build.MODEL}",
        manufacturer = Build.MANUFACTURER,
        androidVersion = Build.VERSION.RELEASE ?: "unknown",
        apiLevel = Build.VERSION.SDK_INT,
        primaryAbi = Build.SUPPORTED_ABIS.firstOrNull() ?: "unknown",
        supportedAbis = Build.SUPPORTED_ABIS.filter { it == "arm64-v8a" }.ifEmpty { Build.SUPPORTED_ABIS.toList() },
        cpuHardware = cpuInfo.first,
        cpuCores = Runtime.getRuntime().availableProcessors(),
        cpuFeatures = cpuInfo.second,
        gpuRenderer = gpuInfo.first,
        gpuVendor = gpuInfo.second,
        glesVersion = gpuInfo.third,
        vulkanSupported = vulkanInfo.supported,
        vulkanLevel = vulkanInfo.level,
        vulkanVersionString = vulkanInfo.versionString,
        vulkanComputeSupported = vulkanInfo.computeSupported,
        burnNativeLoaded = burnProbe.nativeLoaded,
        burnVulkanReady = burnProbe.vulkanWgpuReady,
        totalRamMb = memInfo.totalMem / (1024L * 1024L),
        availableRamMb = memInfo.availMem / (1024L * 1024L),
        lowMemory = memInfo.lowMemory,
        thermalReadings = thermals,
        availableBackends = backends,
        compatibilityMatrix = matrix,
      )
      _hardwareProfile.value = profile
      eventBus.emit(
        type = EventType.HARDWARE_TELEMETRY_UPDATED,
        source = source,
        summary = "Hardware inspected: ${profile.primaryAbi}, ${profile.cpuCores} cores, VulkanHW=${profile.vulkanSupported}, BurnSO=${profile.burnNativeLoaded}",
      )
      profile
    }

  fun readThermals(): List<ThermalReading> {
    val zones = mutableListOf<ThermalReading>()
    val thermalDir = File("/sys/class/thermal")
    if (!thermalDir.exists() || !thermalDir.canRead()) return zones
    thermalDir.listFiles()?.filter { it.name.startsWith("thermal_zone") }?.take(8)?.forEach { dir ->
      runCatching {
        val type = File(dir, "type").takeIf { it.canRead() }?.readText()?.trim() ?: dir.name
        val rawTemp = File(dir, "temp").takeIf { it.canRead() }?.readText()?.trim()?.toDoubleOrNull()
        if (rawTemp != null) {
          val celsius = if (rawTemp > 200.0) rawTemp / 1000.0 else rawTemp
          if (celsius in -20.0..150.0) {
            zones.add(ThermalReading(type, celsius))
          }
        }
      }
    }
    return zones
  }

  private fun readCpuInfo(): Pair<String, List<String>> {
    var hardware = Build.HARDWARE
    val features = linkedSetOf<String>()
    runCatching {
      val text = File("/proc/cpuinfo").takeIf { it.canRead() }?.readText().orEmpty()
      text.lineSequence().forEach { line ->
        val idx = line.indexOf(':')
        if (idx > 0) {
          val key = line.substring(0, idx).trim().lowercase()
          val value = line.substring(idx + 1).trim()
          if (key == "hardware" || key == "model name") {
            if (value.isNotEmpty()) hardware = value
          } else if (key == "features" || key == "flags") {
            value.split(Regex("\\s+")).filter { it.isNotBlank() }.take(16).forEach { features.add(it) }
          }
        }
      }
    }
    return hardware to features.toList()
  }

  private fun readGpuInfo(): Triple<String, String, String> {
    var renderer = "Unknown GPU"
    var vendor = "Unknown"
    var version = "GLES"
    runCatching {
      val dpy = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
      if (dpy != EGL14.EGL_NO_DISPLAY) {
        val vers = IntArray(2)
        if (EGL14.eglInitialize(dpy, vers, 0, vers, 1)) {
          val configAttr = intArrayOf(
            EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_NONE,
          )
          val configs = arrayOfNulls<EGLConfig>(1)
          val numConfigs = IntArray(1)
          EGL14.eglChooseConfig(dpy, configAttr, 0, configs, 0, 1, numConfigs, 0)
          val cfg = configs[0]
          if (cfg != null) {
            val surf = EGL14.eglCreatePbufferSurface(
              dpy, cfg, intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE), 0
            )
            val ctx = EGL14.eglCreateContext(
              dpy, cfg, EGL14.EGL_NO_CONTEXT, intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE), 0
            )
            if (ctx != EGL14.EGL_NO_CONTEXT && surf != EGL14.EGL_NO_SURFACE) {
              EGL14.eglMakeCurrent(dpy, surf, surf, ctx)
              renderer = GLES20.glGetString(GLES20.GL_RENDERER) ?: renderer
              vendor = GLES20.glGetString(GLES20.GL_VENDOR) ?: vendor
              version = GLES20.glGetString(GLES20.GL_VERSION) ?: version
              EGL14.eglMakeCurrent(dpy, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
              EGL14.eglDestroySurface(dpy, surf)
              EGL14.eglDestroyContext(dpy, ctx)
            }
          }
          EGL14.eglTerminate(dpy)
        }
      }
    }
    return Triple(renderer, vendor, version)
  }

  private data class VulkanInfo(
    val supported: Boolean,
    val level: Int,
    val versionString: String,
    val computeSupported: Boolean,
  )

  private fun readVulkanInfo(pm: PackageManager): VulkanInfo {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.N) {
      return VulkanInfo(false, -1, "N/A", false)
    }
    val features: Array<FeatureInfo> = pm.systemAvailableFeatures ?: emptyArray()
    var level = -1
    var rawVersion = 0
    var compute = false
    for (f in features) {
      when (f.name) {
        PackageManager.FEATURE_VULKAN_HARDWARE_LEVEL -> level = f.version
        PackageManager.FEATURE_VULKAN_HARDWARE_VERSION -> rawVersion = f.version
        PackageManager.FEATURE_VULKAN_HARDWARE_COMPUTE -> compute = true
      }
    }
    val supported = rawVersion > 0 || level >= 0
    val major = (rawVersion ushr 22) and 0x3FF
    val minor = (rawVersion ushr 12) and 0x3FF
    val patch = rawVersion and 0xFFF
    val versionStr = if (rawVersion > 0) "$major.$minor.$patch" else if (supported) "1.0+" else "None"
    return VulkanInfo(supported, level, versionStr, compute)
  }
}
