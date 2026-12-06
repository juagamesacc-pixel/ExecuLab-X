package com.example.execlab.model.inference

import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import com.example.execlab.core.common.JobType
import com.example.execlab.core.common.ModelFormat
import com.example.execlab.core.common.TensorDtype
import com.example.execlab.core.database.JobEntity
import com.example.execlab.core.database.TensorEntity
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.jobmanager.JobService
import com.example.execlab.data.repositories.AppStateRepository
import com.example.execlab.executorch.runtime.ExecuTorchEngine
import com.example.execlab.executorch.runtime.ExecuTorchExecutionReport
import com.example.execlab.executorch.runtime.ExecuTorchInputSpec
import com.example.execlab.executorch.runtime.ExecuTorchOutputNode
import com.example.execlab.model.registry.ModelService
import com.example.execlab.model.tensor.NpyCodec
import com.example.execlab.model.tensor.TensorService
import com.example.execlab.training.NativeTrainingEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.zip.ZipInputStream

data class InferenceSession(
  val sessionId: String,
  val modelId: String,
  val methodName: String,
  val backend: BackendType,
  val stepCount: Int = 0,
  val lastLatencyMs: Double = 0.0,
  val lastActualBackend: String = "",
  val stateTensors: List<String> = emptyList(),
  val createdAtMs: Long = System.currentTimeMillis(),
)

data class InferenceOutputItem(
  val index: Int,
  val kind: String,
  val tensorEntity: TensorEntity?,
  val scalarValue: String?,
  val diffFromPreviousMaxAbs: Double? = null,
)

data class InferenceRunResult(
  val runId: String,
  val modelId: String,
  val modelName: String,
  val methodName: String,
  val requestedBackend: BackendType,
  val actualBackend: String,
  val delegateInitialized: Boolean,
  val cpuFallback: Boolean,
  val loadTimeMs: Double,
  val warmupTimeMs: Double,
  val latencyMs: Double,
  val peakPssMb: Double,
  val outputs: List<InferenceOutputItem>,
  val runtimeLogs: List<String>,
  val timestampMs: Long = System.currentTimeMillis(),
)

class InferenceService(
  private val modelService: ModelService,
  private val execuTorchEngine: ExecuTorchEngine,
  private val tensorService: TensorService,
  private val jobService: JobService,
  private val stateRepository: AppStateRepository,
  private val eventBus: ApplicationEventBus,
) {
  private val sessions = ConcurrentHashMap<String, InferenceSession>()
  private val streamingFlags = ConcurrentHashMap<String, AtomicBoolean>()

  private val _activeSessions = MutableStateFlow<List<InferenceSession>>(emptyList())
  val activeSessions: StateFlow<List<InferenceSession>> = _activeSessions.asStateFlow()

  private val _lastResult = MutableStateFlow<InferenceRunResult?>(null)
  val lastResult: StateFlow<InferenceRunResult?> = _lastResult.asStateFlow()

  private val _inferenceHistory = MutableStateFlow<List<InferenceRunResult>>(emptyList())
  val inferenceHistory: StateFlow<List<InferenceRunResult>> = _inferenceHistory.asStateFlow()

  suspend fun runInference(
    modelIdOrName: String,
    methodName: String = "forward",
    backend: BackendType = BackendType.AUTO,
    inputs: List<ExecuTorchInputSpec>,
    warmupRun: Boolean = false,
    sessionId: String? = null,
    source: EventSource = EventSource.UI,
  ): InferenceRunResult = withContext(Dispatchers.IO) {
    val model = modelService.getModel(modelIdOrName)
      ?: throw IllegalArgumentException("Model not found: $modelIdOrName")
    val isPte = model.format == ModelFormat.EXECUTORCH_PTE.wireName
    val isBundle = model.format == ModelFormat.MODEL_BUNDLE.wireName
    if (!isPte && !isBundle) {
      throw IllegalStateException(
        "Model '${model.name}' has format '${model.format}' and cannot execute directly. Export to .pte or Trained Bundle first."
      )
    }

    val effectiveBackend = if (backend == BackendType.AUTO) {
      BackendType.entries.firstOrNull { it.wireName == model.selectedBackend } ?: BackendType.XNNPACK
    } else {
      backend
    }

    val runId = IdGenerator.newId("inf")
    eventBus.emit(
      type = EventType.INFERENCE_STARTED,
      source = source,
      summary = "Inference started: ${model.name}.$methodName (${effectiveBackend.wireName})",
      projectId = model.projectId,
      resourceId = model.id,
      payload = mapOf("runId" to runId, "method" to methodName, "backend" to effectiveBackend.wireName),
    )

    try {
      val report = if (isPte) {
        execuTorchEngine.execute(
          modelId = model.id,
          filePath = model.artifactPath,
          methodName = methodName,
          requestedBackend = effectiveBackend,
          inputs = inputs,
          warmupRun = warmupRun,
        )
      } else {
        executeTrainedBundle(
          modelId = model.id,
          artifactPath = model.artifactPath,
          methodName = methodName,
          requestedBackend = effectiveBackend,
          inputs = inputs,
        )
      }

      val prevOutputs = _lastResult.value?.takeIf { it.modelId == model.id && it.methodName == methodName }?.outputs
      val outputItems = report.outputs.map { node ->
        val tensorEntity = if (node.kind == "tensor" && node.rawBytes != null && node.dtype != null) {
          tensorService.createTensorFromRawBytes(
            projectId = model.projectId,
            name = "${model.name}_${methodName}_out_${node.index}",
            shape = node.shape,
            dtype = node.dtype,
            rawLittleEndianBytes = node.rawBytes,
            source = source,
          )
        } else null

        val prevTensorId = prevOutputs?.getOrNull(node.index)?.tensorEntity?.id
        val diff = if (tensorEntity != null && prevTensorId != null) {
          runCatching { tensorService.compareTensors(tensorEntity.id, prevTensorId).maxAbsDiff }.getOrNull()
        } else null

        InferenceOutputItem(
          index = node.index,
          kind = node.kind,
          tensorEntity = tensorEntity,
          scalarValue = node.scalarValue,
          diffFromPreviousMaxAbs = diff,
        )
      }

      val runResult = InferenceRunResult(
        runId = runId,
        modelId = model.id,
        modelName = model.name,
        methodName = methodName,
        requestedBackend = effectiveBackend,
        actualBackend = report.actualBackend,
        delegateInitialized = report.delegateInitialized,
        cpuFallback = report.cpuFallback,
        loadTimeMs = report.loadTimeMs,
        warmupTimeMs = report.warmupTimeMs,
        latencyMs = report.latencyMs,
        peakPssMb = report.peakPssMb,
        outputs = outputItems,
        runtimeLogs = report.runtimeLogs,
      )

      _lastResult.value = runResult
      _inferenceHistory.update { (listOf(runResult) + it).take(50) }
      stateRepository.updateRuntimeStatus {
        it.copy(executorchReady = true, activeBackend = report.actualBackend)
      }

      if (sessionId != null) {
        sessions[sessionId]?.let { existing ->
          val updated = existing.copy(
            stepCount = existing.stepCount + 1,
            lastLatencyMs = report.latencyMs,
            lastActualBackend = report.actualBackend,
            stateTensors = outputItems.mapNotNull { it.tensorEntity?.id },
          )
          sessions[sessionId] = updated
          _activeSessions.value = sessions.values.toList()
        }
      }

      eventBus.emit(
        type = EventType.INFERENCE_COMPLETED,
        source = source,
        summary = "Inference completed: ${model.name} in ${"%.2f".format(report.latencyMs)} ms (${report.actualBackend})",
        projectId = model.projectId,
        resourceId = model.id,
        payload = mapOf(
          "runId" to runId,
          "latencyMs" to "%.3f".format(report.latencyMs),
          "actualBackend" to report.actualBackend,
          "cpuFallback" to report.cpuFallback.toString(),
          "outputCount" to outputItems.size.toString(),
        ),
      )
      runResult
    } catch (t: Throwable) {
      eventBus.emit(
        type = EventType.INFERENCE_FAILED,
        source = source,
        summary = "Inference failed on ${model.name}: ${t.message}",
        projectId = model.projectId,
        resourceId = model.id,
        payload = mapOf("runId" to runId, "error" to (t.message ?: "unknown")),
      )
      throw t
    }
  }

  suspend fun runBatchInferenceJob(
    modelId: String,
    methodName: String,
    backend: BackendType,
    batchInputs: List<List<ExecuTorchInputSpec>>,
    source: EventSource,
  ): JobEntity {
    val model = modelService.getModel(modelId) ?: throw IllegalArgumentException("Model not found: $modelId")
    return jobService.submitJob(
      type = JobType.INFERENCE_BATCH,
      title = "Batch inference: ${model.name} (${batchInputs.size} items)",
      projectId = model.projectId,
      source = source,
    ) { ctx ->
      val latencies = mutableListOf<Double>()
      val total = batchInputs.size.coerceAtLeast(1)
      for ((idx, itemInputs) in batchInputs.withIndex()) {
        val res = runInference(
          modelIdOrName = model.id,
          methodName = methodName,
          backend = backend,
          inputs = itemInputs,
          warmupRun = idx == 0,
          source = source,
        )
        latencies.add(res.latencyMs)
        ctx.reportProgress((idx + 1).toFloat() / total, "Batch item ${idx + 1}/$total: ${"%.2f".format(res.latencyMs)} ms")
      }
      JSONObject().apply {
        put("items", latencies.size)
        put("mean_latency_ms", if (latencies.isNotEmpty()) latencies.average() else 0.0)
        put("latencies_ms", JSONArray(latencies))
      }.toString()
    }
  }

  suspend fun startStreamingInference(
    modelId: String,
    methodName: String,
    backend: BackendType,
    inputsProvider: () -> List<ExecuTorchInputSpec>,
    intervalMs: Long = 500L,
    maxSteps: Int = 50,
    source: EventSource = EventSource.UI,
  ): JobEntity {
    val model = modelService.getModel(modelId) ?: throw IllegalArgumentException("Model not found: $modelId")
    val activeFlag = AtomicBoolean(true)
    var createdJobId = ""
    val job = jobService.submitJob(
      type = JobType.STREAMING_INFERENCE,
      title = "Stream: ${model.name}.$methodName",
      projectId = model.projectId,
      source = source,
      onCancelHook = { activeFlag.set(false) },
    ) { ctx ->
      createdJobId = ctx.jobId
      streamingFlags[ctx.jobId] = activeFlag
      var step = 0
      try {
        while (activeFlag.get() && step < maxSteps) {
          val res = runInference(
            modelIdOrName = model.id,
            methodName = methodName,
            backend = backend,
            inputs = inputsProvider(),
            source = source,
          )
          step++
          ctx.reportProgress(
            step.toFloat() / maxSteps,
            "Stream #$step: ${"%.2f".format(res.latencyMs)} ms (${res.actualBackend})",
          )
          delay(intervalMs)
        }
      } catch (ce: CancellationException) {
        throw ce
      } finally {
        streamingFlags.remove(ctx.jobId)
      }
      JSONObject().put("steps_completed", step).toString()
    }
    if (createdJobId.isNotEmpty()) streamingFlags[createdJobId] = activeFlag
    return job
  }

  suspend fun stopStreaming(jobId: String, source: EventSource = EventSource.UI): Boolean {
    streamingFlags[jobId]?.set(false)
    return jobService.cancelJob(jobId, source)
  }

  fun createSession(modelId: String, methodName: String = "forward", backend: BackendType = BackendType.AUTO): InferenceSession {
    val session = InferenceSession(
      sessionId = IdGenerator.newId("ises"),
      modelId = modelId,
      methodName = methodName,
      backend = backend,
    )
    sessions[session.sessionId] = session
    _activeSessions.value = sessions.values.toList()
    return session
  }

  fun resetSession(sessionId: String): InferenceSession? {
    val existing = sessions[sessionId] ?: return null
    val reset = existing.copy(stepCount = 0, lastLatencyMs = 0.0, stateTensors = emptyList())
    sessions[sessionId] = reset
    _activeSessions.value = sessions.values.toList()
    return reset
  }

  fun inspectSession(sessionId: String): InferenceSession? = sessions[sessionId]

  private fun executeTrainedBundle(
    modelId: String,
    artifactPath: String,
    methodName: String,
    requestedBackend: BackendType,
    inputs: List<ExecuTorchInputSpec>,
  ): ExecuTorchExecutionReport {
    val file = File(artifactPath)
    require(file.exists()) { "Exported model bundle not found on disk: $artifactPath" }
    val lt0 = System.nanoTime()
    var weightsJson: String? = null
    ZipInputStream(file.inputStream()).use { zis ->
      var entry = zis.nextEntry
      while (entry != null) {
        if (entry.name == "weights.json") {
          weightsJson = zis.readBytes().toString(Charsets.UTF_8)
          break
        }
        entry = zis.nextEntry
      }
    }
    val ckpt = NativeTrainingEngine.decodeCheckpointJson(
      weightsJson ?: throw IllegalStateException("Bundle '${file.name}' does not contain weights.json")
    )
    val loadMs = (System.nanoTime() - lt0) / 1_000_000.0

    val firstInput = inputs.firstOrNull()
    val inFloats = if (firstInput?.rawLittleEndianBytes != null) {
      NpyCodec.bytesToFloats(firstInput.rawLittleEndianBytes, firstInput.dtype)
    } else {
      FloatArray(ckpt.inputDim) { 0.0f }
    }
    val inDoubles = DoubleArray(ckpt.inputDim) { idx -> inFloats.getOrElse(idx) { 0f }.toDouble() }

    val t0 = System.nanoTime()
    val outDoubles = NativeTrainingEngine.forwardSample(
      layers = ckpt.layers,
      input = inDoubles,
      featureMeans = ckpt.featureMeans,
      featureStds = ckpt.featureStds,
    )
    val execMs = (System.nanoTime() - t0) / 1_000_000.0

    val outFloats = FloatArray(outDoubles.size) { i -> outDoubles[i].toFloat() }
    val outBytes = NpyCodec.floatsToBytes(outFloats)
    val node = ExecuTorchOutputNode(
      index = 0,
      kind = "tensor",
      dtype = TensorDtype.FLOAT32,
      shape = listOf(1L, outFloats.size.toLong()),
      rawBytes = outBytes,
      scalarValue = null,
    )
    return ExecuTorchExecutionReport(
      modelId = modelId,
      methodName = methodName,
      requestedBackend = requestedBackend,
      actualBackend = "ExecuLab Trained Runtime (Export Bundle)",
      delegateInitialized = true,
      cpuFallback = false,
      loadTimeMs = loadMs,
      warmupTimeMs = 0.0,
      latencyMs = execMs,
      peakPssMb = 0.0,
      outputs = listOf(node),
      runtimeLogs = listOf(
        "Loaded trained checkpoint weights (${ckpt.layers.size} layers, epoch=${ckpt.epoch})",
        "Executed forward pass on ${inDoubles.size}-dim input -> ${outFloats.size}-dim output",
        "Note: Run included AOT export_pte.py script on a PyTorch host to lower to native ExecuTorch .pte",
      ),
    )
  }
}
