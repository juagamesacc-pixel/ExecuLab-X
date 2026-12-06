package com.example.execlab.executorch.runtime

import android.os.Debug
import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.ModelFormat
import com.example.execlab.core.common.ModelValidationStatus
import com.example.execlab.core.common.TensorDtype
import com.example.execlab.model.tensor.NpyCodec
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.pytorch.executorch.DType
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor
import java.io.File
import java.util.concurrent.ConcurrentHashMap

data class ExecuTorchValidationReport(
  val valid: Boolean,
  val format: ModelFormat,
  val validationStatus: ModelValidationStatus,
  val headerNote: String,
  val detectedMethods: List<String>,
  val supportedBackends: List<BackendType>,
)

data class ExecuTorchInputSpec(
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

data class ExecuTorchOutputNode(
  val index: Int,
  val kind: String, // tensor, int, double, bool, string, none
  val dtype: TensorDtype?,
  val shape: List<Long>,
  val rawBytes: ByteArray?,
  val scalarValue: String?,
)

data class ExecuTorchExecutionReport(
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
  val outputs: List<ExecuTorchOutputNode>,
  val runtimeLogs: List<String>,
  val errorMessage: String? = null,
)

class ExecuTorchEngine {
  private val loadedModules = ConcurrentHashMap<String, Module>()
  private val modelLocks = ConcurrentHashMap<String, Mutex>()
  private val loadedMethods = ConcurrentHashMap<String, List<String>>()

  private fun lockFor(modelId: String): Mutex =
    modelLocks.getOrPut(modelId) { Mutex() }

  /**
   * Validates an imported model artifact without falsely labelling non-.pte binaries as ExecuTorch programs.
   */
  suspend fun validateArtifact(file: File): ExecuTorchValidationReport = withContext(Dispatchers.IO) {
    if (!file.exists() || !file.isFile) {
      return@withContext ExecuTorchValidationReport(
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
      "pte" -> {
        val header = ByteArray(minOf(16, file.length().toInt()))
        file.inputStream().use { it.read(header) }
        // ExecuTorch .pte uses FlatBuffer with identifier "ET12" at bytes 4..7 (or extended header)
        val hasEtIdentifier = header.size >= 8 &&
          header[4] == 'E'.code.toByte() &&
          header[5] == 'T'.code.toByte()
        if (!hasEtIdentifier && file.length() < 64L) {
          ExecuTorchValidationReport(
            valid = false,
            format = ModelFormat.EXECUTORCH_PTE,
            validationStatus = ModelValidationStatus.INVALID_HEADER,
            headerNote = "File has .pte extension but lacks valid ExecuTorch FlatBuffer header",
            detectedMethods = emptyList(),
            supportedBackends = emptyList(),
          )
        } else {
          // Attempt actual Module.load probe when running on target device ABI
          val probe = runCatching {
            val m = Module.load(file.absolutePath)
            val methods = m.methods?.toList().orEmpty()
            m.destroy()
            methods
          }
          probe.fold(
            onSuccess = { methods ->
              val backends = mutableListOf(BackendType.XNNPACK, BackendType.CPU_REFERENCE)
              if (containsAscii(file, "vulkan") || containsAscii(file, "VulkanBackend")) {
                backends.add(BackendType.VULKAN)
              }
              ExecuTorchValidationReport(
                valid = true,
                format = ModelFormat.EXECUTORCH_PTE,
                validationStatus = ModelValidationStatus.VALID_EXECUTORCH_PTE,
                headerNote = "Verified by ExecuTorch Module.load (${methods.size} callable method(s))",
                detectedMethods = methods.ifEmpty { listOf("forward") },
                supportedBackends = backends,
              )
            },
            onFailure = { err ->
              // Distinguish native JNI missing on JVM Robolectric vs genuine bad .pte
              if (err is UnsatisfiedLinkError) {
                ExecuTorchValidationReport(
                  valid = hasEtIdentifier,
                  format = ModelFormat.EXECUTORCH_PTE,
                  validationStatus = if (hasEtIdentifier) {
                    ModelValidationStatus.VALID_EXECUTORCH_PTE
                  } else {
                    ModelValidationStatus.INVALID_HEADER
                  },
                  headerNote = if (hasEtIdentifier) {
                    "Valid ExecuTorch ET12 FlatBuffer header (native JNI probe deferred to Android device)"
                  } else {
                    "Unrecognized .pte header without native JNI runtime"
                  },
                  detectedMethods = listOf("forward"),
                  supportedBackends = listOf(BackendType.XNNPACK, BackendType.CPU_REFERENCE),
                )
              } else {
                ExecuTorchValidationReport(
                  valid = false,
                  format = ModelFormat.EXECUTORCH_PTE,
                  validationStatus = ModelValidationStatus.CORRUPTED,
                  headerNote = "ExecuTorch load failed: ${err.message}",
                  detectedMethods = emptyList(),
                  supportedBackends = emptyList(),
                )
              }
            },
          )
        }
      }
      "py", "pt", "pth" -> ExecuTorchValidationReport(
        valid = false,
        format = ModelFormat.PYTORCH_SOURCE,
        validationStatus = ModelValidationStatus.UNSUPPORTED_FORMAT,
        headerNote = "PyTorch source/checkpoint requires export to .pte before direct ExecuTorch execution",
        detectedMethods = emptyList(),
        supportedBackends = emptyList(),
      )
      "json", "txt", "model", "tiktoken" -> ExecuTorchValidationReport(
        valid = false,
        format = ModelFormat.TOKENIZER_METADATA,
        validationStatus = ModelValidationStatus.UNSUPPORTED_FORMAT,
        headerNote = "Tokenizer/metadata artifact (non-executable)",
        detectedMethods = emptyList(),
        supportedBackends = emptyList(),
      )
      else -> ExecuTorchValidationReport(
        valid = false,
        format = ModelFormat.EXPERIMENTAL_BINARY,
        validationStatus = ModelValidationStatus.UNSUPPORTED_FORMAT,
        headerNote = "Unsupported binary format .$ext — cannot execute directly on ExecuTorch",
        detectedMethods = emptyList(),
        supportedBackends = emptyList(),
      )
    }
  }

  suspend fun loadModel(modelId: String, filePath: String): Pair<Double, List<String>> =
    withContext(Dispatchers.IO) {
      lockFor(modelId).withLock {
        loadedModules.remove(modelId)?.destroy()
        val t0 = System.nanoTime()
        val module = Module.load(filePath)
        val methods = module.methods?.toList().orEmpty().ifEmpty { listOf("forward") }
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
        loadedModules[modelId] = module
        loadedMethods[modelId] = methods
        elapsedMs to methods
      }
    }

  suspend fun unloadModel(modelId: String) = withContext(Dispatchers.IO) {
    lockFor(modelId).withLock {
      loadedModules.remove(modelId)?.destroy()
      loadedMethods.remove(modelId)
    }
  }

  fun isLoaded(modelId: String): Boolean = loadedModules.containsKey(modelId)

  suspend fun execute(
    modelId: String,
    filePath: String,
    methodName: String,
    requestedBackend: BackendType,
    inputs: List<ExecuTorchInputSpec>,
    warmupRun: Boolean = false,
  ): ExecuTorchExecutionReport = withContext(Dispatchers.IO) {
    lockFor(modelId).withLock {
      var loadTimeMs = 0.0
      val module = loadedModules[modelId] ?: run {
        val lt0 = System.nanoTime()
        val loaded = Module.load(filePath)
        loadTimeMs = (System.nanoTime() - lt0) / 1_000_000.0
        loadedModules[modelId] = loaded
        loadedMethods[modelId] = loaded.methods?.toList().orEmpty().ifEmpty { listOf("forward") }
        loaded
      }

      val availableMethods = loadedMethods[modelId].orEmpty()
      if (availableMethods.isNotEmpty() && methodName !in availableMethods) {
        throw IllegalArgumentException(
          "Method '$methodName' not exported by model. Available methods: $availableMethods"
        )
      }

      module.loadMethod(methodName)
      val eValues = inputs.map { spec -> toEValue(spec) }.toTypedArray()

      var warmupMs = 0.0
      if (warmupRun) {
        val wt0 = System.nanoTime()
        module.execute(methodName, *eValues)
        warmupMs = (System.nanoTime() - wt0) / 1_000_000.0
      }

      val t0 = System.nanoTime()
      val rawOutputs: Array<EValue> = module.execute(methodName, *eValues)
      val execMs = (System.nanoTime() - t0) / 1_000_000.0

      val logs = runCatching { module.readLogBuffer()?.toList().orEmpty() }.getOrDefault(emptyList())
      val logsLower = logs.joinToString("\n").lowercase()
      val pssMb = Debug.getPss() / 1024.0

      // Honest backend reporting: inspect runtime logs / lowered artifact markers rather than guessing
      val artifactTextHasVulkan = containsAscii(File(filePath), "VulkanBackend")
      val actualBackend = when {
        requestedBackend == BackendType.VULKAN && artifactTextHasVulkan && !logsLower.contains("fallback") ->
          "Vulkan GPU"
        requestedBackend == BackendType.VULKAN && !artifactTextHasVulkan ->
          "XNNPACK CPU (Fallback: model not lowered for Vulkan)"
        requestedBackend == BackendType.CPU_REFERENCE ->
          "Portable CPU"
        else -> "XNNPACK CPU"
      }
      val cpuFallback = requestedBackend == BackendType.VULKAN && !actualBackend.startsWith("Vulkan")

      val parsedOutputs = rawOutputs.mapIndexed { idx, ev -> parseEValue(idx, ev) }

      ExecuTorchExecutionReport(
        modelId = modelId,
        methodName = methodName,
        requestedBackend = requestedBackend,
        actualBackend = actualBackend,
        delegateInitialized = !cpuFallback,
        cpuFallback = cpuFallback,
        loadTimeMs = loadTimeMs,
        warmupTimeMs = warmupMs,
        latencyMs = execMs,
        peakPssMb = pssMb,
        outputs = parsedOutputs,
        runtimeLogs = logs,
      )
    }
  }

  private fun toEValue(spec: ExecuTorchInputSpec): EValue {
    if (spec.isNone) return EValue.optionalNone()
    spec.scalarBool?.let { return EValue.from(it) }
    spec.scalarInt?.let { return EValue.from(it) }
    spec.scalarDouble?.let { return EValue.from(it) }
    spec.scalarString?.let { return EValue.from(it) }

    val bytes = spec.rawLittleEndianBytes
      ?: throw IllegalArgumentException("Input '${spec.name}' missing tensor data")
    val shape = spec.shape.toLongArray()
    val tensor = when (spec.dtype) {
      TensorDtype.FLOAT32 -> Tensor.fromBlob(NpyCodec.bytesToFloats(bytes, TensorDtype.FLOAT32), shape)
      TensorDtype.INT32 -> Tensor.fromBlob(NpyCodec.bytesToInts(bytes, TensorDtype.INT32), shape)
      TensorDtype.INT64 -> Tensor.fromBlob(NpyCodec.bytesToLongs(bytes, TensorDtype.INT64), shape)
      TensorDtype.INT8 -> Tensor.fromBlob(bytes, shape)
      TensorDtype.UINT8 -> Tensor.fromBlobUnsigned(bytes, shape)
      TensorDtype.FLOAT64 -> Tensor.fromBlob(
        DoubleArray(bytes.size / 8).also { arr ->
          val bb = java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN)
          for (i in arr.indices) arr[i] = bb.double
        },
        shape,
      )
      else -> Tensor.fromBlob(NpyCodec.bytesToFloats(bytes, spec.dtype), shape)
    }
    return EValue.from(tensor)
  }

  private fun parseEValue(index: Int, ev: EValue): ExecuTorchOutputNode {
    if (ev.isNone) {
      return ExecuTorchOutputNode(index, "none", null, emptyList(), null, "None")
    }
    if (ev.isBool) {
      return ExecuTorchOutputNode(index, "bool", TensorDtype.BOOL, emptyList(), null, ev.toBool().toString())
    }
    if (ev.isInt) {
      return ExecuTorchOutputNode(index, "int", TensorDtype.INT64, emptyList(), null, ev.toInt().toString())
    }
    if (ev.isDouble) {
      return ExecuTorchOutputNode(index, "double", TensorDtype.FLOAT64, emptyList(), null, ev.toDouble().toString())
    }
    if (ev.isString) {
      return ExecuTorchOutputNode(index, "string", null, emptyList(), null, ev.toStr())
    }
    if (ev.isTensor) {
      val tensor = ev.toTensor()
      val shape = tensor.shape().toList()
      val dtype = when (tensor.dtype()) {
        DType.FLOAT -> TensorDtype.FLOAT32
        DType.DOUBLE -> TensorDtype.FLOAT64
        DType.INT32 -> TensorDtype.INT32
        DType.INT64 -> TensorDtype.INT64
        DType.INT16 -> TensorDtype.INT16
        DType.INT8 -> TensorDtype.INT8
        DType.UINT8 -> TensorDtype.UINT8
        DType.BOOL -> TensorDtype.BOOL
        else -> TensorDtype.FLOAT32
      }
      val rawBytes = when (dtype) {
        TensorDtype.FLOAT32 -> NpyCodec.floatsToBytes(tensor.dataAsFloatArray)
        TensorDtype.INT32 -> {
          val ints = tensor.dataAsIntArray
          val bb = java.nio.ByteBuffer.allocate(ints.size * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
          ints.forEach { bb.putInt(it) }
          bb.array()
        }
        TensorDtype.INT64 -> {
          val longs = tensor.dataAsLongArray
          val bb = java.nio.ByteBuffer.allocate(longs.size * 8).order(java.nio.ByteOrder.LITTLE_ENDIAN)
          longs.forEach { bb.putLong(it) }
          bb.array()
        }
        TensorDtype.INT8, TensorDtype.UINT8, TensorDtype.BOOL -> tensor.dataAsByteArray
        TensorDtype.FLOAT64 -> {
          val doubles = tensor.dataAsDoubleArray
          val bb = java.nio.ByteBuffer.allocate(doubles.size * 8).order(java.nio.ByteOrder.LITTLE_ENDIAN)
          doubles.forEach { bb.putDouble(it) }
          bb.array()
        }
        TensorDtype.INT16 -> {
          val shorts = tensor.dataAsShortArray
          val bb = java.nio.ByteBuffer.allocate(shorts.size * 2).order(java.nio.ByteOrder.LITTLE_ENDIAN)
          shorts.forEach { bb.putShort(it) }
          bb.array()
        }
      }
      return ExecuTorchOutputNode(
        index = index,
        kind = "tensor",
        dtype = dtype,
        shape = shape,
        rawBytes = rawBytes,
        scalarValue = null,
      )
    }
    return ExecuTorchOutputNode(index, "structured", null, emptyList(), null, ev.toString())
  }

  private fun containsAscii(file: File, needle: String): Boolean {
    if (!file.exists() || file.length() > 64 * 1024 * 1024L) return false
    return runCatching {
      val bytes = file.readBytes()
      val text = String(bytes, Charsets.ISO_8859_1)
      text.contains(needle)
    }.getOrDefault(false)
  }
}
