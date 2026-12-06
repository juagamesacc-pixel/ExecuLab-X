package com.example.execlab.model.inference

import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import com.example.execlab.core.common.JobType
import com.example.execlab.core.common.ModelFormat
import com.example.execlab.core.database.JobEntity
import com.example.execlab.core.database.TensorEntity
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.jobmanager.JobService
import com.example.execlab.data.repositories.AppStateRepository
import com.example.execlab.model.registry.ModelService
import com.example.execlab.model.tensor.TensorService
import com.example.execlab.runtime.ComputeRuntimeEngine
import com.example.execlab.runtime.RuntimeInputSpec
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
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean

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
  private val runtimeEngine: ComputeRuntimeEngine,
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
    inputs: List<RuntimeInputSpec>,
    warmupRun: Boolean = false,
    sessionId: String? = null,
    source: EventSource = EventSource.UI,
  ): InferenceRunResult = withContext(Dispatchers.IO) {
    val model = modelService.getModel(modelIdOrName)
      ?: throw IllegalArgumentException("Model not found: $modelIdOrName")
    val isBurnWeights = model.format == ModelFormat.BURN_WEIGHTS.wireName
    val isBundle = model.format == ModelFormat.MODEL_BUNDLE.wireName
    if (!isBurnWeights && !isBundle) {
      throw IllegalStateException(
        "Model '${model.name}' has format '${model.format}' and cannot execute directly. Export to Burn weights JSON or Trained Bundle first."
      )
    }

    val effectiveBackend = if (backend == BackendType.AUTO) {
      BackendType.entries.firstOrNull { it.wireName == model.selectedBackend } ?: BackendType.AUTO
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
      val report = runtimeEngine.execute(
        modelId = model.id,
        filePath = model.artifactPath,
        methodName = methodName,
        requestedBackend = effectiveBackend,
        inputs = inputs,
        warmupRun = warmupRun,
      )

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
        it.copy(activeBackend = report.actualBackend)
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
    batchInputs: List<List<RuntimeInputSpec>>,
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
    inputsProvider: () -> List<RuntimeInputSpec>,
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
}
