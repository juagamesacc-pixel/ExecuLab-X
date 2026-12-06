package com.example.execlab.runtime

import org.json.JSONObject

data class BurnProbeResult(
  val nativeLoaded: Boolean,
  val burnVersion: String,
  val vulkanWgpuReady: Boolean,
  val flexCpuReady: Boolean,
  val activeBackend: String,
  val detail: String,
)

data class BurnInferenceOutcome(
  val ok: Boolean,
  val actualBackend: String,
  val usedVulkan: Boolean,
  val outputs: FloatArray,
  val outputShape: IntArray,
  val latencyMs: Double,
  val error: String?,
)

object BurnNativeBridge {
  @Volatile
  var isNativeLoaded: Boolean = false
    private set

  @Volatile
  var loadError: String? = null
    private set

  init {
    try {
      System.loadLibrary("burn_lab")
      isNativeLoaded = true
      loadError = null
    } catch (t: UnsatisfiedLinkError) {
      isNativeLoaded = false
      loadError = t.message ?: "libburn_lab.so not packaged (build via GitHub workflow)"
    } catch (t: Throwable) {
      isNativeLoaded = false
      loadError = t.message ?: "Failed loading libburn_lab.so"
    }
  }

  @JvmStatic
  private external fun nativeProbeRuntime(preferVulkan: Boolean): String

  @JvmStatic
  private external fun nativeTrainModel(requestJson: String, preferVulkan: Boolean): String

  @JvmStatic
  private external fun nativeRunInference(
    weightsJson: String,
    inputFloats: FloatArray,
    inputShape: IntArray,
    preferVulkan: Boolean,
  ): String

  fun probeRuntime(preferVulkan: Boolean): BurnProbeResult {
    if (!isNativeLoaded) {
      return BurnProbeResult(
        nativeLoaded = false,
        burnVersion = "Burn 0.22 (native .so not present)",
        vulkanWgpuReady = false,
        flexCpuReady = false,
        activeBackend = "XNNPACK CPU (Fallback)",
        detail = loadError ?: "libburn_lab.so is built in CI for arm64-v8a; using Kotlin/XNNPACK CPU fallback.",
      )
    }
    return runCatching {
      val raw = nativeProbeRuntime(preferVulkan)
      val o = JSONObject(raw)
      BurnProbeResult(
        nativeLoaded = true,
        burnVersion = o.optString("burn_version", "0.22"),
        vulkanWgpuReady = o.optBoolean("vulkan_wgpu_ready", false),
        flexCpuReady = o.optBoolean("flex_cpu_ready", true),
        activeBackend = o.optString("active_backend", "Burn Flex CPU"),
        detail = o.optString("detail", ""),
      )
    }.getOrElse { err ->
      BurnProbeResult(
        nativeLoaded = isNativeLoaded,
        burnVersion = "0.22",
        vulkanWgpuReady = false,
        flexCpuReady = false,
        activeBackend = "XNNPACK CPU (Fallback)",
        detail = "Burn JNI probe failed: ${err.message}",
      )
    }
  }

  fun trainModelJson(requestJson: String, preferVulkan: Boolean): JSONObject? {
    if (!isNativeLoaded) return null
    return runCatching {
      val raw = nativeTrainModel(requestJson, preferVulkan)
      JSONObject(raw)
    }.getOrNull()
  }

  fun runInference(
    weightsJson: String,
    inputFloats: FloatArray,
    inputShape: IntArray,
    preferVulkan: Boolean,
  ): BurnInferenceOutcome? {
    if (!isNativeLoaded) return null
    return runCatching {
      val raw = nativeRunInference(weightsJson, inputFloats, inputShape, preferVulkan)
      val o = JSONObject(raw)
      val ok = o.optBoolean("ok", false)
      val outArr = o.optJSONArray("outputs")
      val outFloats = if (outArr != null) FloatArray(outArr.length()) { outArr.getDouble(it).toFloat() } else FloatArray(0)
      val shapeArr = o.optJSONArray("output_shape")
      val outShape = if (shapeArr != null) IntArray(shapeArr.length()) { shapeArr.getInt(it) } else intArrayOf(1, outFloats.size)
      BurnInferenceOutcome(
        ok = ok,
        actualBackend = o.optString("actual_backend", "Burn Flex CPU"),
        usedVulkan = o.optBoolean("used_vulkan", false),
        outputs = outFloats,
        outputShape = outShape,
        latencyMs = o.optDouble("latency_ms", 0.0),
        error = o.optString("error").takeIf { it.isNotBlank() && it != "null" },
      )
    }.getOrNull()
  }
}
