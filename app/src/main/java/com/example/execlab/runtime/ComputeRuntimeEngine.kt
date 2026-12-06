package com.example.execlab.runtime

import android.os.Debug
import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.ModelFormat
import com.example.execlab.core.common.ModelValidationStatus
import com.example.execlab.core.common.TensorDtype
import com.example.execlab.model.tensor.NpyCodec
import com.example.execlab.training.NativeTrainingEngine
import com.example.execlab.training.SerializedModelCheckpoint
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.zip.ZipInputStream

data class ArtifactValidationReport(
  val valid: Boolean,
  val format: ModelFormat,
  val validationStatus: ModelValidationStatus,
  val headerNote: String,
  val detectedMethods: List<String>,
  val supportedBackends: List<BackendType>,
)

data class RuntimeInputSpec(
  val name: String,
  val dtype: TensorDtype,
  val shape: List<Long>,
  val rawLittleEndianBytes: ByteArray? = null,
  val scalarBool: Boolean? = null,
  val scalarInt: Long? = null,
  val scalarDouble: Double? = null,
  val scalarString: String? = null,
  val isNone: Boolean = false,
)

data class RuntimeOutputNode(
  val index: Int,
  val kind: String, // tensor, int, double, bool, string, none
  val dtype: TensorDtype?,
  val shape: List<Long>,
  val rawBytes: ByteArray?,
  val scalarValue: String?,
)

data class RuntimeExecutionReport(
  val modelId: String,
  val methodName: String,
  val requestedBackend: BackendType,
  val actualBackend: String,
  val delegateInitialized: Boolean,
  val cpuFallback: Boolean,
  val loadTimeMs: Double,
  val warmupTimeMs: Double,
  val latencyMs: Double,
  val peakPssMb: Double,
  val outputs: List<RuntimeOutputNode>,
  val runtimeLogs: List<String>,
  val errorMessage: String? = null,
)

/**
 * Unified inference engine backing Burn Vulkan (WGPU GPU), Burn Flex CPU, and XNNPACK/Kotlin CPU fallback.
 * Reads portable Burn/ExecuLab JSON weight files and .zip weight bundles without PyTorch ExecuTorch/.pte.
 */
class ComputeRuntimeEngine(
  private val runtimePreferences: RuntimePreferences? = null,
) {
  private data class LoadedWeightModel(
    val rawWeightsJson: String,
    val checkpoint: SerializedModelCheckpoint,
    val methods: List<String> = listOf("forward"),
  )

  private val loadedModels = ConcurrentHashMap<String, LoadedWeightModel>()
  private val modelLocks = ConcurrentHashMap<String, Mutex>()

  private fun lockFor(modelId: String): Mutex = modelLocks.getOrPut(modelId) { Mutex() }

  suspend fun validateArtifact(file: File): ArtifactValidationReport = withContext(Dispatchers.IO) {
    if (!file.exists() || !file.isFile) {
      return@withContext ArtifactValidationReport(
        valid = false,
        format = ModelFormat.EXPERIMENTAL_BINARY,
        validationStatus = ModelValidationStatus.CORRUPTED,
        headerNote = "Artifact file does not exist on disk",
        detectedMethods = emptyList(),
        supportedBackends = emptyList(),
      )
    }

    val ext = file.extension.lowercase()
    return@withContext when (ext) {
      "json" -> {
        val text = runCatching { file.readText() }.getOrDefault("")
        val parsed = runCatching { NativeTrainingEngine.decodeCheckpointJson(text) }.getOrNull()
        if (parsed != null && parsed.layers.isNotEmpty()) {
          ArtifactValidationReport(
            valid = true,
            format = ModelFormat.BURN_WEIGHTS,
            validationStatus = ModelValidationStatus.VALID_BURN_ARTIFACT,
            headerNote = "Valid Burn/ExecuLab weights JSON (${parsed.layers.size} layers, in=${parsed.inputDim}, out=${parsed.outputDim})",
            detectedMethods = listOf("forward"),
            supportedBackends = listOf(BackendType.VULKAN, BackendType.XNNPACK, BackendType.CPU_REFERENCE),
          )
        } else {
          ArtifactValidationReport(
            valid = false,
            format = ModelFormat.TOKENIZER_METADATA,
            validationStatus = ModelValidationStatus.UNSUPPORTED_FORMAT,
            headerNote = "JSON metadata/tokenizer file (not an executable weight checkpoint)",
            detectedMethods = emptyList(),
            supportedBackends = emptyList(),
          )
        }
      }
      "zip" -> {
        val weightsJson = extractWeightsFromZip(file)
        val parsed = weightsJson?.let { runCatching { NativeTrainingEngine.decodeCheckpointJson(it) }.getOrNull() }
        if (parsed != null && parsed.layers.isNotEmpty()) {
          ArtifactValidationReport(
            valid = true,
            format = ModelFormat.MODEL_BUNDLE,
            validationStatus = ModelValidationStatus.VALID_BUNDLE,
            headerNote = "Valid ExecuLab Weight Bundle (${parsed.layers.size} layers, epoch=${parsed.epoch})",
            detectedMethods = listOf("forward"),
            supportedBackends = listOf(BackendType.VULKAN, BackendType.XNNPACK, BackendType.CPU_REFERENCE),
          )
        } else {
          ArtifactValidationReport(
            valid = false,
            format = ModelFormat.EXPERIMENTAL_BINARY,
            validationStatus = ModelValidationStatus.INVALID_HEADER,
            headerNote = "ZIP archive missing valid weights.json payload",
            detectedMethods = emptyList(),
            supportedBackends = emptyList(),
          )
        }
      }
      "npy" -> ArtifactValidationReport(
        valid = false,
        format = ModelFormat.NPY_WEIGHTS,
        validationStatus = ModelValidationStatus.UNSUPPORTED_FORMAT,
        headerNote = "NumPy array (.npy) weight/tensor snapshot; inspect in Tensor Lab",
        detectedMethods = emptyList(),
        supportedBackends = emptyList(),
      )
      "py", "pt", "pth" -> ArtifactValidationReport(
        valid = false,
        format = ModelFormat.PYTORCH_SOURCE,
        validationStatus = ModelValidationStatus.UNSUPPORTED_FORMAT,
        headerNote = "Source script/checkpoint (.py/.pt); train or export to Burn weights JSON to execute directly",
        detectedMethods = emptyList(),
        supportedBackends = emptyList(),
      )
      "txt", "model", "tiktoken" -> ArtifactValidationReport(
        valid = false,
        format = ModelFormat.TOKENIZER_METADATA,
        validationStatus = ModelValidationStatus.UNSUPPORTED_FORMAT,
        headerNote = "Tokenizer / vocabulary / text metadata artifact",
        detectedMethods = emptyList(),
        supportedBackends = emptyList(),
      )
      else -> ArtifactValidationReport(
        valid = false,
        format = ModelFormat.EXPERIMENTAL_BINARY,
        validationStatus = ModelValidationStatus.UNSUPPORTED_FORMAT,
        headerNote = "Binary weight/custom artifact (.$ext) — inspect or wrap in Burn weights JSON",
        detectedMethods = emptyList(),
        supportedBackends = emptyList(),
      )
    }
  }

  suspend fun loadModel(modelId: String, filePath: String): Pair<Double, List<String>> =
    withContext(Dispatchers.IO) {
      lockFor(modelId).withLock {
        val t0 = System.nanoTime()
        val loaded = readWeightModelFromFile(File(filePath))
        loadedModels[modelId] = loaded
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
        elapsedMs to loaded.methods
      }
    }

  suspend fun unloadModel(modelId: String): Unit = withContext(Dispatchers.IO) {
    lockFor(modelId).withLock {
      loadedModels.remove(modelId)
      Unit
    }
  }

  fun isLoaded(modelId: String): Boolean = loadedModels.containsKey(modelId)

  suspend fun execute(
    modelId: String,
    filePath: String,
    methodName: String,
    requestedBackend: BackendType,
    inputs: List<RuntimeInputSpec>,
    warmupRun: Boolean = false,
  ): RuntimeExecutionReport = withContext(Dispatchers.IO) {
    lockFor(modelId).withLock {
      var loadTimeMs = 0.0
      val loaded = loadedModels[modelId] ?: run {
        val lt0 = System.nanoTime()
        val parsed = readWeightModelFromFile(File(filePath))
        loadTimeMs = (System.nanoTime() - lt0) / 1_000_000.0
        loadedModels[modelId] = parsed
        parsed
      }

      if (methodName !in loaded.methods && methodName != "forward") {
        throw IllegalArgumentException("Method '$methodName' unavailable; supported: ${loaded.methods}")
      }

      val ckpt = loaded.checkpoint
      val firstInput = inputs.firstOrNull()
      val inFloats = extractInputFloats(firstInput, ckpt.inputDim)
      val batchSize = (inFloats.size / ckpt.inputDim.coerceAtLeast(1)).coerceAtLeast(1)

      val vulkanSwitchOn = runtimePreferences?.vulkanEnabled?.value ?: true
      val preferVulkan = when (requestedBackend) {
        BackendType.VULKAN -> vulkanSwitchOn
        BackendType.AUTO -> vulkanSwitchOn
        BackendType.XNNPACK, BackendType.CPU_REFERENCE -> false
      }

      val logs = mutableListOf<String>()
      logs.add("Model loaded (${ckpt.layers.size} layers, in=${ckpt.inputDim}, out=${ckpt.outputDim})")
      logs.add("Global Vulkan switch=${if (vulkanSwitchOn) "ON" else "OFF"}, requested=${requestedBackend.wireName}")

      var warmupMs = 0.0
      if (warmupRun) {
        val wt0 = System.nanoTime()
        runForwardOnce(loaded.rawWeightsJson, ckpt, inFloats, batchSize, preferVulkan)
        warmupMs = (System.nanoTime() - wt0) / 1_000_000.0
      }

      val t0 = System.nanoTime()
      val (outFloats, usedBurnNative, burnOutcome) = runForwardOnce(
        loaded.rawWeightsJson,
        ckpt,
        inFloats,
        batchSize,
        preferVulkan,
      )
      val execMs = (System.nanoTime() - t0) / 1_000_000.0
      val pssMb = runCatching { Debug.getPss() / 1024.0 }.getOrDefault(0.0)

      val actualBackend: String
      val delegateInitialized: Boolean
      val cpuFallback: Boolean

      when {
        preferVulkan && burnOutcome?.ok == true && burnOutcome.usedVulkan -> {
          actualBackend = "Burn Vulkan GPU (WGPU)"
          delegateInitialized = true
          cpuFallback = false
          logs.add("Executed on native Rust Burn Vulkan (WGPU) in ${"%.2f".format(burnOutcome.latencyMs)} ms")
        }
        preferVulkan && burnOutcome?.ok == true && !burnOutcome.usedVulkan -> {
          actualBackend = "Burn Flex / XNNPACK CPU (Vulkan unavailable)"
          delegateInitialized = false
          cpuFallback = requestedBackend == BackendType.VULKAN
          logs.add("Vulkan unavailable; executed on native Rust Burn Flex CPU fallback")
        }
        !preferVulkan && requestedBackend == BackendType.CPU_REFERENCE -> {
          actualBackend = "Portable CPU Fallback"
          delegateInitialized = true
          cpuFallback = false
          logs.add("Executed on Portable CPU fallback")
        }
        !preferVulkan && burnOutcome?.ok == true -> {
          actualBackend = "XNNPACK / Burn Flex CPU"
          delegateInitialized = true
          cpuFallback = false
          logs.add("Vulkan switch OFF or XNNPACK selected -> executed on Burn Flex / XNNPACK CPU")
        }
        preferVulkan && !BurnNativeBridge.isNativeLoaded -> {
          actualBackend = "XNNPACK CPU (Fallback: libburn_lab.so not loaded)"
          delegateInitialized = false
          cpuFallback = true
          logs.add("libburn_lab.so not packaged in current build; fell back to XNNPACK CPU engine")
        }
        else -> {
          actualBackend = "XNNPACK CPU"
          delegateInitialized = true
          cpuFallback = false
          logs.add("Executed on XNNPACK CPU engine")
        }
      }

      val outBytes = NpyCodec.floatsToBytes(outFloats)
      val node = RuntimeOutputNode(
        index = 0,
        kind = "tensor",
        dtype = TensorDtype.FLOAT32,
        shape = listOf(batchSize.toLong(), ckpt.outputDim.toLong()),
        rawBytes = outBytes,
        scalarValue = null,
      )

      RuntimeExecutionReport(
        modelId = modelId,
        methodName = methodName,
        requestedBackend = requestedBackend,
        actualBackend = actualBackend,
        delegateInitialized = delegateInitialized,
        cpuFallback = cpuFallback,
        loadTimeMs = loadTimeMs,
        warmupTimeMs = warmupMs,
        latencyMs = execMs,
        peakPssMb = pssMb,
        outputs = listOf(node),
        runtimeLogs = logs,
      )
    }
  }

  private fun runForwardOnce(
    weightsJson: String,
    ckpt: SerializedModelCheckpoint,
    inFloats: FloatArray,
    batchSize: Int,
    preferVulkan: Boolean,
  ): Triple<FloatArray, Boolean, BurnInferenceOutcome?> {
    if (BurnNativeBridge.isNativeLoaded) {
      val burnRes = BurnNativeBridge.runInference(
        weightsJson = weightsJson,
        inputFloats = inFloats,
        inputShape = intArrayOf(batchSize, ckpt.inputDim),
        preferVulkan = preferVulkan,
      )
      if (burnRes != null && burnRes.ok) {
        return Triple(burnRes.outputs, true, burnRes)
      }
    }

    val outDim = ckpt.outputDim.coerceAtLeast(1)
    val inDim = ckpt.inputDim.coerceAtLeast(1)
    val allOut = FloatArray(batchSize * outDim)
    for (b in 0 until batchSize) {
      val slice = DoubleArray(inDim) { i -> inFloats.getOrElse(b * inDim + i) { 0f }.toDouble() }
      val y = NativeTrainingEngine.forwardSample(
        layers = ckpt.layers,
        input = slice,
        featureMeans = ckpt.featureMeans,
        featureStds = ckpt.featureStds,
      )
      for (j in 0 until minOf(outDim, y.size)) {
        allOut[b * outDim + j] = y[j].toFloat()
      }
    }
    return Triple(allOut, false, null)
  }

  private fun extractInputFloats(spec: RuntimeInputSpec?, inputDim: Int): FloatArray {
    if (spec == null) return FloatArray(inputDim)
    if (spec.rawLittleEndianBytes != null) {
      val arr = NpyCodec.bytesToFloats(spec.rawLittleEndianBytes, spec.dtype)
      if (arr.isNotEmpty()) return arr
    }
    spec.scalarDouble?.let { v -> return FloatArray(inputDim) { v.toFloat() } }
    spec.scalarInt?.let { v -> return FloatArray(inputDim) { v.toFloat() } }
    spec.scalarBool?.let { v -> return FloatArray(inputDim) { if (v) 1f else 0f } }
    spec.scalarString?.let { text ->
      return FloatArray(inputDim) { idx ->
        if (idx < text.length) text[idx].code.toFloat() / 255f else 0f
      }
    }
    return FloatArray(inputDim)
  }

  private fun readWeightModelFromFile(file: File): LoadedWeightModel {
    require(file.exists() && file.isFile) { "Model artifact not found on disk: ${file.absolutePath}" }
    val rawJson = when (file.extension.lowercase()) {
      "zip" -> extractWeightsFromZip(file)
        ?: throw IllegalStateException("Bundle '${file.name}' missing weights.json")
      "json" -> file.readText()
      else -> throw IllegalStateException("Format '.${file.extension}' is not directly executable; export to Burn weights JSON or bundle")
    }
    // Validate JSON structure cleanly
    runCatching { JSONObject(rawJson) }.getOrElse {
      throw IllegalStateException("Invalid weights JSON in '${file.name}'")
    }
    val ckpt = NativeTrainingEngine.decodeCheckpointJson(rawJson)
    return LoadedWeightModel(rawWeightsJson = rawJson, checkpoint = ckpt)
  }

  private fun extractWeightsFromZip(file: File): String? = runCatching {
    var result: String? = null
    ZipInputStream(file.inputStream()).use { zis ->
      var entry = zis.nextEntry
      while (entry != null) {
        if (entry.name == "weights.json") {
          result = zis.readBytes().toString(Charsets.UTF_8)
          break
        }
        entry = zis.nextEntry
      }
    }
    result
  }.getOrNull()
}
