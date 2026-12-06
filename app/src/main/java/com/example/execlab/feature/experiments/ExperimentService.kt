package com.example.execlab.feature.experiments

import android.os.Build
import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import com.example.execlab.core.common.JobType
import com.example.execlab.core.database.ExperimentDao
import com.example.execlab.core.database.ExperimentEntity
import com.example.execlab.core.database.JobEntity
import com.example.execlab.core.database.WorkflowDao
import com.example.execlab.core.database.WorkflowEntity
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.filesystem.FilesystemService
import com.example.execlab.core.jobmanager.JobService
import com.example.execlab.model.inference.InferenceRunResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

class ExperimentService(
  private val experimentDao: ExperimentDao,
  private val workflowDao: WorkflowDao,
  private val filesystemService: FilesystemService,
  private val jobService: JobService,
  private val eventBus: ApplicationEventBus,
) {
  suspend fun createExperiment(
    projectId: String,
    name: String,
    modelId: String? = null,
    methodName: String? = null,
    backendRequested: String = BackendType.AUTO.wireName,
    backendActual: String = "XNNPACK CPU",
    status: String = "COMPLETED",
    latencyMs: Double = 0.0,
    inputSummaryJson: String = "{}",
    outputSummaryJson: String = "{}",
    metricsJson: String = "{}",
    notes: String = "",
    source: EventSource = EventSource.UI,
    datasetId: String? = null,
    scriptPath: String? = null,
    configJson: String = "{}",
    parametersJson: String = "{}",
    logsText: String = "",
    runtimeInfoJson: String = defaultRuntimeInfoJson(backendActual),
  ): ExperimentEntity = withContext(Dispatchers.IO) {
    val id = IdGenerator.newId("exp")
    val entity = ExperimentEntity(
      id = id,
      projectId = projectId,
      name = name.trim().ifEmpty { id },
      modelId = modelId,
      methodName = methodName,
      backendRequested = backendRequested,
      backendActual = backendActual,
      status = status,
      latencyMs = latencyMs,
      inputSummaryJson = inputSummaryJson,
      outputSummaryJson = outputSummaryJson,
      metricsJson = metricsJson,
      notes = notes,
      createdAtMs = System.currentTimeMillis(),
      createdBy = source.wireName,
      revision = 1L,
      datasetId = datasetId,
      scriptPath = scriptPath,
      configJson = configJson,
      parametersJson = parametersJson,
      logsText = logsText,
      runtimeInfoJson = runtimeInfoJson,
    )
    experimentDao.upsert(entity)
    eventBus.emit(
      type = EventType.EXPERIMENT_CREATED,
      source = source,
      summary = "Saved experiment '${entity.name}' (${"%.2f".format(latencyMs)} ms)",
      projectId = projectId,
      resourceId = id,
      revision = 1L,
    )
    entity
  }

  suspend fun saveFromInference(
    projectId: String,
    name: String,
    result: InferenceRunResult,
    notes: String = "",
    source: EventSource = EventSource.UI,
    datasetId: String? = null,
    parametersJson: String = "{}",
  ): ExperimentEntity {
    val outSummary = JSONArray().apply {
      result.outputs.forEach { o ->
        put(JSONObject().apply {
          put("index", o.index)
          put("kind", o.kind)
          o.tensorEntity?.let { t ->
            put("tensor_id", t.id)
            put("shape", t.shapeJson)
            put("dtype", t.dtype)
            put("mean", t.meanVal)
            put("min", t.minVal)
            put("max", t.maxVal)
          }
          o.scalarValue?.let { put("value", it) }
        })
      }
    }.toString()
    val metrics = JSONObject().apply {
      put("latency_ms", result.latencyMs)
      put("load_time_ms", result.loadTimeMs)
      put("warmup_time_ms", result.warmupTimeMs)
      put("peak_pss_mb", result.peakPssMb)
      put("cpu_fallback", result.cpuFallback)
    }.toString()
    val config = JSONObject().apply {
      put("model_id", result.modelId)
      put("model_name", result.modelName)
      put("method_name", result.methodName)
      put("requested_backend", result.requestedBackend.wireName)
      put("actual_backend", result.actualBackend)
    }.toString()
    return createExperiment(
      projectId = projectId,
      name = name,
      modelId = result.modelId,
      methodName = result.methodName,
      backendRequested = result.requestedBackend.wireName,
      backendActual = result.actualBackend,
      status = "COMPLETED",
      latencyMs = result.latencyMs,
      outputSummaryJson = outSummary,
      metricsJson = metrics,
      notes = notes,
      source = source,
      datasetId = datasetId,
      configJson = config,
      parametersJson = parametersJson,
      logsText = result.runtimeLogs.joinToString("\n"),
      runtimeInfoJson = defaultRuntimeInfoJson(result.actualBackend),
    )
  }

  suspend fun getExperiment(id: String): ExperimentEntity? = experimentDao.getById(id)

  suspend fun deleteExperiment(id: String): Boolean = withContext(Dispatchers.IO) {
    experimentDao.getById(id) ?: return@withContext false
    experimentDao.deleteById(id)
    true
  }

  fun compareExperiments(a: ExperimentEntity, b: ExperimentEntity): JSONObject {
    val aMetrics = runCatching { JSONObject(a.metricsJson) }.getOrElse { JSONObject() }
    val bMetrics = runCatching { JSONObject(b.metricsJson) }.getOrElse { JSONObject() }
    val aParams = runCatching { JSONObject(a.parametersJson) }.getOrElse { JSONObject() }
    val bParams = runCatching { JSONObject(b.parametersJson) }.getOrElse { JSONObject() }

    val metricDiffs = JSONObject()
    val allKeys = (aMetrics.keys().asSequence().toSet() + bMetrics.keys().asSequence().toSet())
    for (k in allKeys) {
      val av = aMetrics.optDouble(k, Double.NaN)
      val bv = bMetrics.optDouble(k, Double.NaN)
      if (!av.isNaN() && !bv.isNaN()) {
        metricDiffs.put(k, JSONObject().put("a", av).put("b", bv).put("delta", av - bv))
      }
    }

    return JSONObject().apply {
      put(
        "experiment_a",
        JSONObject()
          .put("id", a.id)
          .put("name", a.name)
          .put("status", a.status)
          .put("latency_ms", a.latencyMs)
          .put("backend", a.backendActual)
          .put("model_id", a.modelId ?: JSONObject.NULL)
          .put("dataset_id", a.datasetId ?: JSONObject.NULL)
          .put("script_path", a.scriptPath ?: JSONObject.NULL)
          .put("parameters", aParams),
      )
      put(
        "experiment_b",
        JSONObject()
          .put("id", b.id)
          .put("name", b.name)
          .put("status", b.status)
          .put("latency_ms", b.latencyMs)
          .put("backend", b.backendActual)
          .put("model_id", b.modelId ?: JSONObject.NULL)
          .put("dataset_id", b.datasetId ?: JSONObject.NULL)
          .put("script_path", b.scriptPath ?: JSONObject.NULL)
          .put("parameters", bParams),
      )
      put("latency_delta_ms", a.latencyMs - b.latencyMs)
      put("speedup_factor", if (b.latencyMs > 0.0) a.latencyMs / b.latencyMs else 1.0)
      put("metric_diffs", metricDiffs)
    }
  }

  suspend fun exportExperiment(id: String, relativePath: String, source: EventSource = EventSource.UI): String {
    val exp = experimentDao.getById(id) ?: throw IllegalArgumentException("Experiment not found: $id")
    val json = JSONObject().apply {
      put("id", exp.id)
      put("project_id", exp.projectId)
      put("name", exp.name)
      put("status", exp.status)
      put("model_id", exp.modelId ?: JSONObject.NULL)
      put("dataset_id", exp.datasetId ?: JSONObject.NULL)
      put("script_path", exp.scriptPath ?: JSONObject.NULL)
      put("method", exp.methodName ?: JSONObject.NULL)
      put("backend_requested", exp.backendRequested)
      put("backend_actual", exp.backendActual)
      put("latency_ms", exp.latencyMs)
      put("config", runCatching { JSONObject(exp.configJson) }.getOrElse { JSONObject() })
      put("parameters", runCatching { JSONObject(exp.parametersJson) }.getOrElse { JSONObject() })
      put("metrics", runCatching { JSONObject(exp.metricsJson) }.getOrElse { JSONObject() })
      put("runtime_info", runCatching { JSONObject(exp.runtimeInfoJson) }.getOrElse { JSONObject() })
      put("inputs", runCatching { JSONObject(exp.inputSummaryJson) }.getOrElse { exp.inputSummaryJson })
      put("outputs", runCatching { JSONArray(exp.outputSummaryJson) }.getOrElse { exp.outputSummaryJson })
      put("logs", exp.logsText)
      put("notes", exp.notes)
      put("created_at_ms", exp.createdAtMs)
      put("created_by", exp.createdBy)
    }.toString(2)
    return filesystemService.writeFile(exp.projectId, relativePath, json, source).relativePath
  }

  suspend fun saveWorkflow(
    projectId: String,
    name: String,
    description: String,
    stepsJson: String,
    source: EventSource = EventSource.UI,
  ): WorkflowEntity {
    val wf = WorkflowEntity(
      id = IdGenerator.newId("wf"),
      projectId = projectId,
      name = name,
      description = description,
      stepsJson = stepsJson,
      lastStatus = "READY",
      lastRunAtMs = null,
      updatedAtMs = System.currentTimeMillis(),
    )
    workflowDao.upsert(wf)
    eventBus.emit(
      type = EventType.WORKFLOW_UPDATED,
      source = source,
      summary = "Saved workflow '$name'",
      projectId = projectId,
      resourceId = wf.id,
    )
    return wf
  }

  suspend fun runWorkflowJob(
    workflowId: String,
    source: EventSource,
    stepExecutor: suspend (stepIndex: Int, stepObj: JSONObject) -> JSONObject,
  ): JobEntity {
    val wf = workflowDao.getById(workflowId) ?: throw IllegalArgumentException("Workflow not found: $workflowId")
    val stepsArr = JSONArray(wf.stepsJson)
    return jobService.submitJob(
      type = JobType.AUTOMATION_WORKFLOW,
      title = "Workflow: ${wf.name}",
      projectId = wf.projectId,
      source = source,
    ) { ctx ->
      val results = JSONArray()
      val total = stepsArr.length().coerceAtLeast(1)
      for (i in 0 until stepsArr.length()) {
        val stepObj = stepsArr.getJSONObject(i)
        val stepName = stepObj.optString("name", "step_$i")
        ctx.log("Executing step ${i + 1}/$total: $stepName")
        val stepOut = stepExecutor(i, stepObj)
        results.put(JSONObject().put("step", stepName).put("result", stepOut))
        ctx.reportProgress((i + 1).toFloat() / total)
      }
      workflowDao.upsert(wf.copy(lastStatus = "COMPLETED", lastRunAtMs = System.currentTimeMillis(), updatedAtMs = System.currentTimeMillis()))
      results.toString()
    }
  }

  companion object {
    fun defaultRuntimeInfoJson(backendActual: String = "N/A"): String = JSONObject().apply {
      put("device_model", "${Build.MANUFACTURER} ${Build.MODEL}".trim())
      put("android_sdk", Build.VERSION.SDK_INT)
      put("primary_abi", Build.SUPPORTED_ABIS.firstOrNull() ?: "arm64-v8a")
      put("backend_actual", backendActual)
    }.toString()
  }
}
