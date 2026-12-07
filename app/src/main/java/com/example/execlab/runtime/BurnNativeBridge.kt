package com.example.execlab.runtime

import org.json.JSONObject

data class BurnProbeResult(
  val nativeLoaded: Boolean,
  val burnVersion: String,
  val vulkanWgpuReady: Boolean,
  val flexCpuReady: Boolean,
  val cubeclReady: Boolean = false,
  val onnxIrReady: Boolean = false,
  val compiledOnnxModels: List<String> = emptyList(),
  val activeBackend: String,
  val detail: String,
)

data class BurnOnnxInspectOutcome(
  val ok: Boolean,
  val path: String,
  val inputNames: List<String>,
  val outputNames: List<String>,
  val nodeCount: Int,
  val opTypesPreview: List<String>,
  val compiledOnnxModels: List<String>,
  val error: String?,
)

data class BurnCubeClOutcome(
  val ok: Boolean,
  val backend: String,
  val usedVulkan: Boolean,
  val cubeclJitActive: Boolean,
  val matrixDim: Int,
  val latencyMs: Double,
  val checksum: Float,
  val error: String?,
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

data class BurnTokenizeOutcome(
  val ok: Boolean,
  val ids: IntArray,
  val tokens: List<String>,
  val attentionMask: IntArray,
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

  @JvmStatic
  private external fun nativeExportModelFile(
    weightsJson: String,
    outputPath: String,
    format: String,
    preferVulkan: Boolean,
  ): String

  @JvmStatic
  private external fun nativeTokenizeText(
    tokenizerSource: String,
    isFilePath: Boolean,
    text: String,
    addSpecialTokens: Boolean,
  ): String

  @JvmStatic
  private external fun nativeDecodeTokens(
    tokenizerSource: String,
    isFilePath: Boolean,
    tokenIds: IntArray,
    skipSpecialTokens: Boolean,
  ): String

  @JvmStatic
  private external fun nativeInspectOnnxModel(onnxPath: String): String

  @JvmStatic
  private external fun nativeRunCubeClCompute(preferVulkan: Boolean, matrixDim: Int): String

  fun probeRuntime(preferVulkan: Boolean): BurnProbeResult {
    if (!isNativeLoaded) {
      return BurnProbeResult(
        nativeLoaded = false,
        burnVersion = "Burn 0.22 (native .so not present)",
        vulkanWgpuReady = false,
        flexCpuReady = false,
        cubeclReady = false,
        onnxIrReady = false,
        compiledOnnxModels = emptyList(),
        activeBackend = "XNNPACK CPU (Fallback)",
        detail = loadError ?: "libburn_lab.so is built in CI for arm64-v8a; using Kotlin/XNNPACK CPU fallback.",
      )
    }
    return runCatching {
      val raw = nativeProbeRuntime(preferVulkan)
      val o = JSONObject(raw)
      val compiledArr = o.optJSONArray("compiled_onnx_models")
      val compiledList = if (compiledArr != null) {
        List(compiledArr.length()) { compiledArr.getString(it) }
      } else {
        emptyList()
      }
      BurnProbeResult(
        nativeLoaded = true,
        burnVersion = o.optString("burn_version", "0.22"),
        vulkanWgpuReady = o.optBoolean("vulkan_wgpu_ready", false),
        flexCpuReady = o.optBoolean("flex_cpu_ready", true),
        cubeclReady = o.optBoolean("cubecl_ready", o.optBoolean("vulkan_wgpu_ready", false)),
        onnxIrReady = o.optBoolean("onnx_ir_ready", true),
        compiledOnnxModels = compiledList,
        activeBackend = o.optString("active_backend", "Burn Flex CPU"),
        detail = o.optString("detail", ""),
      )
    }.getOrElse { err ->
      BurnProbeResult(
        nativeLoaded = isNativeLoaded,
        burnVersion = "0.22",
        vulkanWgpuReady = false,
        flexCpuReady = false,
        cubeclReady = false,
        onnxIrReady = false,
        compiledOnnxModels = emptyList(),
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

  fun exportModelFile(
    weightsJson: String,
    outputPath: String,
    format: String = "safetensors",
    preferVulkan: Boolean = false,
  ): Result<String> {
    if (!isNativeLoaded) {
      return Result.failure(IllegalStateException(loadError ?: "libburn_lab.so not loaded"))
    }
    return runCatching {
      val raw = nativeExportModelFile(weightsJson, outputPath, format, preferVulkan)
      val o = JSONObject(raw)
      if (!o.optBoolean("ok", false)) {
        error(o.optString("error", "burn-store export failed"))
      }
      o.optString("output_path", outputPath)
    }
  }

  fun tokenizeText(
    tokenizerSource: String,
    isFilePath: Boolean,
    text: String,
    addSpecialTokens: Boolean = true,
  ): BurnTokenizeOutcome {
    if (!isNativeLoaded) {
      return BurnTokenizeOutcome(
        ok = false,
        ids = IntArray(0),
        tokens = emptyList(),
        attentionMask = IntArray(0),
        error = loadError ?: "libburn_lab.so not loaded",
      )
    }
    return runCatching {
      val raw = nativeTokenizeText(tokenizerSource, isFilePath, text, addSpecialTokens)
      val o = JSONObject(raw)
      val idsJson = o.optJSONArray("ids")
      val tokensJson = o.optJSONArray("tokens")
      val maskJson = o.optJSONArray("attention_mask")
      BurnTokenizeOutcome(
        ok = o.optBoolean("ok", false),
        ids = if (idsJson != null) IntArray(idsJson.length()) { idsJson.getInt(it) } else IntArray(0),
        tokens = if (tokensJson != null) List(tokensJson.length()) { tokensJson.getString(it) } else emptyList(),
        attentionMask = if (maskJson != null) IntArray(maskJson.length()) { maskJson.getInt(it) } else IntArray(0),
        error = o.optString("error").takeIf { it.isNotBlank() && it != "null" },
      )
    }.getOrElse { err ->
      BurnTokenizeOutcome(
        ok = false,
        ids = IntArray(0),
        tokens = emptyList(),
        attentionMask = IntArray(0),
        error = err.message ?: "Native tokenization failed",
      )
    }
  }

  fun decodeTokens(
    tokenizerSource: String,
    isFilePath: Boolean,
    tokenIds: IntArray,
    skipSpecialTokens: Boolean = true,
  ): Result<String> {
    if (!isNativeLoaded) {
      return Result.failure(IllegalStateException(loadError ?: "libburn_lab.so not loaded"))
    }
    return runCatching {
      val raw = nativeDecodeTokens(tokenizerSource, isFilePath, tokenIds, skipSpecialTokens)
      val o = JSONObject(raw)
      if (!o.optBoolean("ok", false)) {
        error(o.optString("error", "Native token decode failed"))
      }
      o.optString("text", "")
    }
  }

  fun inspectOnnxModel(onnxPath: String): BurnOnnxInspectOutcome {
    if (!isNativeLoaded) {
      return BurnOnnxInspectOutcome(
        ok = false,
        path = onnxPath,
        inputNames = emptyList(),
        outputNames = emptyList(),
        nodeCount = 0,
        opTypesPreview = emptyList(),
        compiledOnnxModels = emptyList(),
        error = loadError ?: "libburn_lab.so not loaded",
      )
    }
    return runCatching {
      val raw = nativeInspectOnnxModel(onnxPath)
      val o = JSONObject(raw)
      val inputsArr = o.optJSONArray("inputs")
      val outputsArr = o.optJSONArray("outputs")
      val nodesArr = o.optJSONArray("nodes_preview")
      val compiledArr = o.optJSONArray("compiled_onnx_models")
      BurnOnnxInspectOutcome(
        ok = o.optBoolean("ok", false),
        path = o.optString("path", onnxPath),
        inputNames = if (inputsArr != null) List(inputsArr.length()) { inputsArr.getJSONObject(it).optString("name") } else emptyList(),
        outputNames = if (outputsArr != null) List(outputsArr.length()) { outputsArr.getJSONObject(it).optString("name") } else emptyList(),
        nodeCount = o.optInt("node_count", 0),
        opTypesPreview = if (nodesArr != null) List(nodesArr.length()) { nodesArr.getJSONObject(it).optString("op_type") } else emptyList(),
        compiledOnnxModels = if (compiledArr != null) List(compiledArr.length()) { compiledArr.getString(it) } else emptyList(),
        error = o.optString("error").takeIf { it.isNotBlank() && it != "null" },
      )
    }.getOrElse { err ->
      BurnOnnxInspectOutcome(
        ok = false,
        path = onnxPath,
        inputNames = emptyList(),
        outputNames = emptyList(),
        nodeCount = 0,
        opTypesPreview = emptyList(),
        compiledOnnxModels = emptyList(),
        error = err.message ?: "ONNX inspection failed",
      )
    }
  }

  fun runCubeClCompute(preferVulkan: Boolean, matrixDim: Int = 64): BurnCubeClOutcome {
    if (!isNativeLoaded) {
      return BurnCubeClOutcome(
        ok = false,
        backend = "Unavailable",
        usedVulkan = false,
        cubeclJitActive = false,
        matrixDim = matrixDim,
        latencyMs = 0.0,
        checksum = 0f,
        error = loadError ?: "libburn_lab.so not loaded",
      )
    }
    return runCatching {
      val raw = nativeRunCubeClCompute(preferVulkan, matrixDim)
      val o = JSONObject(raw)
      BurnCubeClOutcome(
        ok = o.optBoolean("ok", false),
        backend = o.optString("backend", "Burn Flex CPU"),
        usedVulkan = o.optBoolean("used_vulkan", false),
        cubeclJitActive = o.optBoolean("cubecl_jit_active", false),
        matrixDim = o.optInt("matrix_dim", matrixDim),
        latencyMs = o.optDouble("latency_ms", 0.0),
        checksum = o.optDouble("checksum", 0.0).toFloat(),
        error = o.optString("error").takeIf { it.isNotBlank() && it != "null" },
      )
    }.getOrElse { err ->
      BurnCubeClOutcome(
        ok = false,
        backend = "Error",
        usedVulkan = false,
        cubeclJitActive = false,
        matrixDim = matrixDim,
        latencyMs = 0.0,
        checksum = 0f,
        error = err.message ?: "CubeCL compute failed",
      )
    }
  }
}
