package com.example.execlab.python.bridge

import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.ProjectService
import com.example.execlab.core.common.TensorDtype
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.filesystem.FilesystemService
import com.example.execlab.core.jobmanager.JobService
import com.example.execlab.core.permissions.SecurityService
import com.example.execlab.data.repositories.AppStateRepository
import com.example.execlab.executorch.hardware.HardwareService
import com.example.execlab.feature.datasets.DatasetService
import com.example.execlab.feature.experiments.ExperimentService
import com.example.execlab.model.benchmarking.BenchmarkService
import com.example.execlab.model.inference.InferenceService
import com.example.execlab.model.registry.ModelService
import com.example.execlab.model.tensor.NpyCodec
import com.example.execlab.model.tensor.TensorService
import com.example.execlab.runtime.RuntimeInputSpec
import com.example.execlab.training.TrainingJsonCodec
import com.example.execlab.training.TrainingService
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Bridge invoked synchronously from Chaquopy Python (which always runs off the main thread).
 * Routes every call into the single shared Kotlin application services so UI, Python, and MCP
 * operate over one source of truth.
 */
class PythonBridge(
  private val projectService: ProjectService,
  private val filesystemService: FilesystemService,
  private val modelService: ModelService,
  private val inferenceService: InferenceService,
  private val tensorService: TensorService,
  private val datasetService: DatasetService,
  private val hardwareService: HardwareService,
  private val benchmarkService: BenchmarkService,
  private val experimentService: ExperimentService,
  private val jobService: JobService,
  private val securityService: SecurityService,
  private val stateRepository: AppStateRepository,
  private val eventBus: ApplicationEventBus,
  private val trainingService: TrainingService? = null,
) {
  fun getAppStatus(): String = runBlocking {
    val rt = stateRepository.runtimeStatus.value
    val mcp = stateRepository.mcpServerState.value
    JSONObject().apply {
      put("active_project_id", stateRepository.activeProjectId.value)
      put("python_ready", rt.pythonReady)
      put("python_version", rt.pythonVersion)
      put("numpy_available", rt.numpyAvailable)
      put("numpy_version", rt.numpyVersion)
      put("burn_native_loaded", rt.burnNativeLoaded)
      put("burn_version", rt.burnVersion)
      put("vulkan_enabled", rt.vulkanEnabled)
      put("vulkan_wgpu_ready", rt.vulkanWgpuReady)
      put("active_backend", rt.activeBackend)
      put("mcp_running", mcp.running)
      put("tunnel_running", mcp.tunnelRunning)
      put("tunnel_url", mcp.tunnelUrl ?: JSONObject.NULL)
      put("projects_count", stateRepository.projects.value.size)
      put("models_count", stateRepository.models.value.size)
      put("datasets_count", stateRepository.datasets.value.size)
      put("experiments_count", stateRepository.experiments.value.size)
    }.toString()
  }

  fun getCapabilities(): String {
    val p = securityService.policy.value
    val rt = stateRepository.runtimeStatus.value
    return JSONObject().apply {
      put("python", true)
      put("numpy", rt.numpyAvailable)
      put("burn_native", rt.burnNativeLoaded)
      put("vulkan_wgpu", rt.vulkanWgpuReady)
      put("mcp_python", p.mcpPythonEnabled)
      put("mcp_models", p.mcpModelEnabled)
      put("mcp_filesystem", p.mcpFilesystemEnabled)
      put("mcp_hardware", p.mcpHardwareEnabled)
    }.toString()
  }

  fun getDiagnostics(): String {
    val storage = filesystemService.computeStorageBreakdown()
    return JSONObject().apply {
      put("storage_total_bytes", storage.totalBytes)
      put("active_jobs", jobService.activeJobCount.value)
      put("recent_events", stateRepository.liveEvents.value.size)
    }.toString()
  }

  fun getRecentEvents(limit: Int): String {
    val arr = JSONArray()
    stateRepository.liveEvents.value.take(limit.coerceIn(1, 200)).forEach { ev ->
      arr.put(JSONObject().apply {
        put("id", ev.eventId)
        put("type", ev.type.name)
        put("source", ev.source.wireName)
        put("summary", ev.summary)
        put("timestamp_ms", ev.timestampMs)
        put("project_id", ev.projectId)
      })
    }
    return arr.toString()
  }

  fun emitPythonEvent(projectId: String, summary: String): String = runBlocking {
    val ev = eventBus.emit(
      type = EventType.PYTHON_OUTPUT_RECEIVED,
      source = EventSource.PYTHON,
      summary = summary,
      projectId = projectId,
    )
    JSONObject().put("event_id", ev.eventId).put("sequence", ev.sequence).toString()
  }

  fun listProjects(): String = runBlocking {
    val arr = JSONArray()
    projectService.listProjects().forEach { p ->
      arr.put(JSONObject().apply {
        put("id", p.id)
        put("name", p.name)
        put("description", p.description)
        put("active_backend", p.activeBackend)
        put("revision", p.revision)
      })
    }
    arr.toString()
  }

  fun getProject(projectId: String): String = runBlocking {
    val p = projectService.getProject(projectId) ?: throw IllegalArgumentException("Project not found: $projectId")
    JSONObject().apply {
      put("id", p.id)
      put("name", p.name)
      put("description", p.description)
      put("active_backend", p.activeBackend)
      put("revision", p.revision)
    }.toString()
  }

  fun createProject(name: String, description: String): String = runBlocking {
    val p = projectService.createProject(name, description, source = EventSource.PYTHON)
    JSONObject().put("id", p.id).put("name", p.name).put("revision", p.revision).toString()
  }

  fun listDirectory(projectId: String, relativeDir: String): String = runBlocking {
    val entries = filesystemService.listDirectory(projectId, relativeDir)
    val arr = JSONArray()
    entries.forEach { e ->
      arr.put(JSONObject().apply {
        put("path", e.relativePath)
        put("name", e.name)
        put("is_directory", e.isDirectory)
        put("size_bytes", e.sizeBytes)
        put("revision", e.revision)
      })
    }
    arr.toString()
  }

  fun readFile(projectId: String, relativePath: String): String = runBlocking {
    filesystemService.readFile(projectId, relativePath)
  }

  fun writeFile(projectId: String, relativePath: String, content: String): String = runBlocking {
    val entry = filesystemService.writeFile(projectId, relativePath, content, EventSource.PYTHON)
    JSONObject().put("path", entry.relativePath).put("size_bytes", entry.sizeBytes).put("revision", entry.revision).toString()
  }

  fun createDirectory(projectId: String, relativePath: String): String = runBlocking {
    val entry = filesystemService.createDirectory(projectId, relativePath, EventSource.PYTHON)
    JSONObject().put("path", entry.relativePath).put("id", entry.id).toString()
  }

  fun renamePath(projectId: String, fromPath: String, toPath: String): String = runBlocking {
    val entry = filesystemService.renamePath(projectId, fromPath, toPath, EventSource.PYTHON)
    JSONObject().put("path", entry.relativePath).put("revision", entry.revision).toString()
  }

  fun movePath(projectId: String, fromPath: String, toPath: String): String = runBlocking {
    val entry = filesystemService.movePath(projectId, fromPath, toPath, EventSource.PYTHON)
    JSONObject().put("path", entry.relativePath).put("revision", entry.revision).toString()
  }

  fun deletePath(projectId: String, relativePath: String): Boolean = runBlocking {
    filesystemService.deletePath(projectId, relativePath, EventSource.PYTHON)
  }

  fun searchWorkspace(projectId: String, query: String): String = runBlocking {
    val matches = filesystemService.searchWorkspace(projectId, query)
    val arr = JSONArray()
    matches.forEach { m ->
      arr.put(JSONObject().put("path", m.relativePath).put("line", m.lineNumber).put("preview", m.linePreview))
    }
    arr.toString()
  }

  fun saveTensorFromNpy(projectId: String, name: String, npyBytes: ByteArray): String = runBlocking {
    val decoded = NpyCodec.decode(npyBytes)
    val entity = tensorService.createTensorFromRawBytes(
      projectId = projectId,
      name = name,
      shape = decoded.shape,
      dtype = decoded.dtype,
      rawLittleEndianBytes = decoded.rawLittleEndianBytes,
      source = EventSource.PYTHON,
    )
    JSONObject().apply {
      put("id", entity.id)
      put("name", entity.name)
      put("shape", JSONArray(entity.shapeJson))
      put("dtype", entity.dtype)
      put("element_count", entity.elementCount)
      put("min", entity.minVal)
      put("max", entity.maxVal)
      put("mean", entity.meanVal)
      put("std", entity.stdVal)
    }.toString()
  }

  fun loadTensorAsNpy(tensorId: String): ByteArray = runBlocking {
    val entity = tensorService.getTensor(tensorId) ?: throw IllegalArgumentException("Tensor not found: $tensorId")
    File(entity.dataFilePath).readBytes()
  }

  fun createTensor(
    projectId: String,
    name: String,
    shapeJson: String,
    dtypeStr: String,
    mode: String,
    seed: Long,
  ): String = runBlocking {
    val shapeArr = JSONArray(shapeJson)
    val shape = List(shapeArr.length()) { shapeArr.getLong(it) }
    val entity = tensorService.createInitializedTensor(
      projectId = projectId,
      name = name,
      shape = shape,
      dtype = TensorDtype.fromWire(dtypeStr),
      mode = mode,
      seed = if (seed >= 0L) seed else null,
      source = EventSource.PYTHON,
    )
    JSONObject().put("id", entity.id).put("name", entity.name).put("shape", JSONArray(entity.shapeJson)).put("dtype", entity.dtype).toString()
  }

  fun inspectTensor(tensorId: String): String = runBlocking {
    val t = tensorService.getTensor(tensorId) ?: throw IllegalArgumentException("Tensor not found: $tensorId")
    JSONObject().apply {
      put("id", t.id)
      put("name", t.name)
      put("shape", JSONArray(t.shapeJson))
      put("dtype", t.dtype)
      put("element_count", t.elementCount)
      put("byte_size", t.byteSize)
      put("min", t.minVal)
      put("max", t.maxVal)
      put("mean", t.meanVal)
      put("std", t.stdVal)
    }.toString()
  }

  fun compareTensors(aId: String, bId: String): String = runBlocking {
    val diff = tensorService.compareTensors(aId, bId)
    JSONObject().apply {
      put("shape_match", diff.shapeMatch)
      put("element_count", diff.elementCount)
      put("max_abs_diff", diff.maxAbsDiff)
      put("mean_abs_diff", diff.meanAbsDiff)
      put("rmse", diff.rmse)
    }.toString()
  }

  fun listModels(): String = runBlocking {
    val arr = JSONArray()
    modelService.listModels().forEach { m ->
      arr.put(modelToJson(m))
    }
    arr.toString()
  }

  fun inspectModel(modelIdOrName: String): String = runBlocking {
    val m = modelService.getModel(modelIdOrName) ?: throw IllegalArgumentException("Model not found: $modelIdOrName")
    modelToJson(m).toString()
  }

  fun validateModel(modelIdOrName: String): String = runBlocking {
    modelToJson(modelService.validateModel(modelIdOrName, EventSource.PYTHON)).toString()
  }

  fun loadModel(modelIdOrName: String): String = runBlocking {
    modelToJson(modelService.loadModel(modelIdOrName, EventSource.PYTHON)).toString()
  }

  fun unloadModel(modelIdOrName: String): String = runBlocking {
    modelToJson(modelService.unloadModel(modelIdOrName, EventSource.PYTHON)).toString()
  }

  fun getModelMethods(modelId: String): String = runBlocking {
    val m = modelService.getModel(modelId) ?: throw IllegalArgumentException("Model not found: $modelId")
    m.methodsJson
  }

  fun runInference(modelId: String, methodName: String, backendWire: String, specsJson: String): String = runBlocking {
    val arr = JSONArray(specsJson)
    val specs = mutableListOf<RuntimeInputSpec>()
    for (i in 0 until arr.length()) {
      val obj = arr.getJSONObject(i)
      val name = obj.optString("name", "input_$i")
      when (obj.optString("kind", "tensor")) {
        "none" -> specs.add(RuntimeInputSpec(name, TensorDtype.FLOAT32, emptyList(), isNone = true))
        "bool" -> specs.add(RuntimeInputSpec(name, TensorDtype.BOOL, emptyList(), scalarBool = obj.getBoolean("value")))
        "int" -> specs.add(RuntimeInputSpec(name, TensorDtype.INT64, emptyList(), scalarInt = obj.getLong("value")))
        "double" -> specs.add(RuntimeInputSpec(name, TensorDtype.FLOAT64, emptyList(), scalarDouble = obj.getDouble("value")))
        "string" -> specs.add(RuntimeInputSpec(name, TensorDtype.UINT8, emptyList(), scalarString = obj.getString("value")))
        else -> {
          val tid = obj.getString("tensor_id")
          val t = tensorService.getTensor(tid) ?: throw IllegalArgumentException("Tensor not found: $tid")
          val decoded = NpyCodec.decode(File(t.dataFilePath).readBytes())
          specs.add(RuntimeInputSpec(name, decoded.dtype, decoded.shape, rawLittleEndianBytes = decoded.rawLittleEndianBytes))
        }
      }
    }
    val backend = BackendType.entries.firstOrNull { it.wireName.equals(backendWire, true) } ?: BackendType.AUTO
    val res = inferenceService.runInference(modelId, methodName, backend, specs, source = EventSource.PYTHON)
    val outArr = JSONArray()
    res.outputs.forEach { o ->
      outArr.put(JSONObject().apply {
        put("index", o.index)
        put("name", "output_${o.index}")
        put("kind", o.kind)
        put("tensor_id", o.tensorEntity?.id)
        put("scalar_value", o.scalarValue)
      })
    }
    JSONObject().apply {
      put("run_id", res.runId)
      put("model_id", res.modelId)
      put("model_name", res.modelName)
      put("method_name", res.methodName)
      put("requested_backend", res.requestedBackend.wireName)
      put("actual_backend", res.actualBackend)
      put("cpu_fallback", res.cpuFallback)
      put("latency_ms", res.latencyMs)
      put("outputs", outArr)
    }.toString()
  }

  fun listDatasets(): String = runBlocking {
    val arr = JSONArray()
    stateRepository.datasets.value.forEach { d ->
      arr.put(JSONObject().apply {
        put("id", d.id)
        put("name", d.name)
        put("format", d.format)
        put("rows", d.rowCount)
        put("columns", d.columnCount)
      })
    }
    arr.toString()
  }

  fun importDataset(projectId: String, relativePath: String, name: String): String = runBlocking {
    val file = filesystemService.resolveSafePath(projectId, relativePath)
    val d = datasetService.importDataset(projectId, file, name.ifBlank { null }, EventSource.PYTHON)
    JSONObject().put("id", d.id).put("name", d.name).put("rows", d.rowCount).put("format", d.format).toString()
  }

  fun previewDataset(datasetId: String, offset: Int, limit: Int): String = runBlocking {
    val p = datasetService.previewDataset(datasetId, offset, limit)
    JSONObject().apply {
      put("dataset_id", p.datasetId)
      put("headers", JSONArray(p.headers))
      put("total_rows", p.totalRows)
      put("rows", JSONArray(p.rows.map { JSONArray(it) }))
    }.toString()
  }

  fun createCsvDataset(projectId: String, name: String, headersJson: String, rowsJson: String): String = runBlocking {
    val hArr = JSONArray(headersJson)
    val rArr = JSONArray(rowsJson)
    val headers = List(hArr.length()) { hArr.getString(it) }
    val rows = List(rArr.length()) { i ->
      val row = rArr.getJSONArray(i)
      List(row.length()) { j -> row.optString(j, "") }
    }
    val d = datasetService.createCsvDatasetFromRows(projectId, name, headers, rows, EventSource.PYTHON)
    JSONObject().put("id", d.id).put("name", d.name).put("rows", d.rowCount).put("columns", d.columnCount).put("format", d.format).toString()
  }

  fun updateDatasetRows(datasetId: String, headersJson: String, rowsJson: String): String = runBlocking {
    val hArr = JSONArray(headersJson)
    val rArr = JSONArray(rowsJson)
    val headers = List(hArr.length()) { hArr.getString(it) }
    val rows = List(rArr.length()) { i ->
      val row = rArr.getJSONArray(i)
      List(row.length()) { j -> row.optString(j, "") }
    }
    val updated = datasetService.updateDatasetRows(datasetId, headers, rows, EventSource.PYTHON)
    JSONObject()
      .put("id", updated.id)
      .put("name", updated.name)
      .put("rows", updated.rowCount)
      .put("columns", updated.columnCount)
      .put("revision", updated.revision)
      .toString()
  }

  fun transformDataset(datasetId: String, operation: String, param: Int): String = runBlocking {
    val d = datasetService.transformDataset(datasetId, operation, param, EventSource.PYTHON)
    JSONObject().put("id", d.id).put("name", d.name).put("rows", d.rowCount).put("format", d.format).toString()
  }

  fun splitDataset(datasetId: String, trainRatio: Double, valRatio: Double): String = runBlocking {
    val list = datasetService.splitDataset(datasetId, trainRatio, valRatio, EventSource.PYTHON)
    val arr = JSONArray()
    list.forEach { d ->
      arr.put(JSONObject().put("id", d.id).put("name", d.name).put("rows", d.rowCount))
    }
    arr.toString()
  }

  fun exportDataset(datasetId: String, relativePath: String): String = runBlocking {
    datasetService.exportToProject(datasetId, relativePath, EventSource.PYTHON)
  }

  fun saveExperimentFromResult(
    projectId: String,
    name: String,
    modelId: String,
    methodName: String,
    requestedBackend: String,
    actualBackend: String,
    latencyMs: Double,
    outputSummaryJson: String,
    metricsJson: String,
    notes: String,
  ): String = runBlocking {
    val exp = experimentService.createExperiment(
      projectId = projectId,
      name = name,
      modelId = modelId,
      methodName = methodName,
      backendRequested = requestedBackend,
      backendActual = actualBackend,
      latencyMs = latencyMs,
      outputSummaryJson = outputSummaryJson,
      metricsJson = metricsJson,
      notes = notes,
      source = EventSource.PYTHON,
    )
    JSONObject().put("id", exp.id).put("name", exp.name).toString()
  }

  fun createExperiment(projectId: String, name: String, metricsJson: String, notes: String): String = runBlocking {
    val exp = experimentService.createExperiment(
      projectId = projectId,
      name = name,
      metricsJson = metricsJson,
      notes = notes,
      source = EventSource.PYTHON,
    )
    JSONObject().put("id", exp.id).put("name", exp.name).toString()
  }

  fun saveExperimentDetailed(
    projectId: String,
    name: String,
    modelId: String,
    datasetId: String,
    scriptPath: String,
    parametersJson: String,
    metricsJson: String,
    logsText: String,
    notes: String,
    latencyMs: Double,
  ): String = runBlocking {
    val exp = experimentService.createExperiment(
      projectId = projectId,
      name = name,
      modelId = modelId.takeIf { it.isNotBlank() },
      datasetId = datasetId.takeIf { it.isNotBlank() },
      scriptPath = scriptPath.takeIf { it.isNotBlank() },
      parametersJson = parametersJson.ifBlank { "{}" },
      metricsJson = metricsJson.ifBlank { "{}" },
      logsText = logsText,
      notes = notes,
      latencyMs = latencyMs,
      backendActual = if (modelId.isBlank()) "Python/NumPy" else stateRepository.runtimeStatus.value.activeBackend,
      source = EventSource.PYTHON,
    )
    JSONObject().put("id", exp.id).put("name", exp.name).put("status", exp.status).toString()
  }

  fun listExperiments(): String {
    val arr = JSONArray()
    stateRepository.experiments.value.forEach { e ->
      arr.put(
        JSONObject()
          .put("id", e.id)
          .put("name", e.name)
          .put("status", e.status)
          .put("latency_ms", e.latencyMs)
          .put("backend", e.backendActual)
          .put("model_id", e.modelId ?: JSONObject.NULL)
          .put("dataset_id", e.datasetId ?: JSONObject.NULL)
      )
    }
    return arr.toString()
  }

  fun getExperiment(id: String): String = runBlocking {
    val e = experimentService.getExperiment(id) ?: throw IllegalArgumentException("Experiment not found: $id")
    JSONObject().apply {
      put("id", e.id)
      put("name", e.name)
      put("status", e.status)
      put("model_id", e.modelId ?: JSONObject.NULL)
      put("dataset_id", e.datasetId ?: JSONObject.NULL)
      put("script_path", e.scriptPath ?: JSONObject.NULL)
      put("latency_ms", e.latencyMs)
      put("backend_actual", e.backendActual)
      put("parameters", runCatching { JSONObject(e.parametersJson) }.getOrElse { JSONObject() })
      put("metrics", runCatching { JSONObject(e.metricsJson) }.getOrElse { JSONObject() })
      put("runtime_info", runCatching { JSONObject(e.runtimeInfoJson) }.getOrElse { JSONObject() })
      put("logs", e.logsText)
      put("notes", e.notes)
    }.toString()
  }

  fun compareExperiments(aId: String, bId: String): String = runBlocking {
    val a = experimentService.getExperiment(aId) ?: throw IllegalArgumentException("Experiment not found: $aId")
    val b = experimentService.getExperiment(bId) ?: throw IllegalArgumentException("Experiment not found: $bId")
    experimentService.compareExperiments(a, b).toString()
  }

  fun inspectHardware(): String = runBlocking {
    val hw = stateRepository.hardwareProfileOrInspect(hardwareService)
    JSONObject().apply {
      put("device_model", hw.deviceModel)
      put("cpu_abi", hw.primaryAbi)
      put("cpu_cores", hw.cpuCores)
      put("gpu_renderer", hw.gpuRenderer)
      put("vulkan_supported", hw.vulkanSupported)
      put("vulkan_version", hw.vulkanVersionString)
      put("available_ram_mb", hw.availableRamMb)
      put("total_ram_mb", hw.totalRamMb)
    }.toString()
  }

  fun listBackends(): String = runBlocking {
    val hw = stateRepository.hardwareProfileOrInspect(hardwareService)
    val arr = JSONArray()
    hw.availableBackends.forEach { b ->
      arr.put(JSONObject().apply {
        put("id", b.backend.wireName)
        put("display_name", b.backend.displayName)
        put("hardware_present", b.hardwarePresent)
        put("delegate_compiled_in", b.runtimeDelegateCompiledIn)
        put("note", b.note)
      })
    }
    arr.toString()
  }

  fun benchmarkModel(modelId: String, method: String, backendWire: String, warmup: Int, runs: Int): String = runBlocking {
    val backend = BackendType.entries.firstOrNull { it.wireName.equals(backendWire, true) } ?: BackendType.XNNPACK
    val dummy = listOf(
      RuntimeInputSpec(
        name = "input_0",
        dtype = TensorDtype.FLOAT32,
        shape = listOf(1, 4),
        rawLittleEndianBytes = NpyCodec.floatsToBytes(floatArrayOf(0.1f, 0.2f, 0.3f, 0.4f)),
      )
    )
    val bmk = benchmarkService.runBenchmark(modelId, method, backend, dummy, warmup, runs, EventSource.PYTHON)
    JSONObject().apply {
      put("id", bmk.id)
      put("actual_backend", bmk.actualBackend)
      put("median_ms", bmk.medianLatencyMs)
      put("p90_ms", bmk.p90LatencyMs)
      put("p95_ms", bmk.p95LatencyMs)
      put("throughput_ips", bmk.throughputPerSec)
    }.toString()
  }

  fun listJobs(): String {
    val arr = JSONArray()
    stateRepository.jobs.value.forEach { j ->
      arr.put(JSONObject().put("id", j.id).put("title", j.title).put("status", j.status).put("progress", j.progress))
    }
    return arr.toString()
  }

  fun getJob(jobId: String): String = runBlocking {
    val j = jobService.getJob(jobId) ?: throw IllegalArgumentException("Job not found: $jobId")
    JSONObject().put("id", j.id).put("status", j.status).put("progress", j.progress).put("logs", j.logsText).toString()
  }

  fun cancelJob(jobId: String): Boolean = runBlocking {
    jobService.cancelJob(jobId, EventSource.PYTHON)
  }

  fun listTrainingModels(): String = runBlocking {
    val ts = trainingService ?: return@runBlocking "[]"
    val arr = JSONArray()
    ts.listModels().forEach { m ->
      arr.put(
        JSONObject()
          .put("id", m.id)
          .put("name", m.name)
          .put("framework", m.framework)
          .put("architecture_type", m.architectureType)
          .put("input_dim", m.inputDim)
          .put("output_dim", m.outputDim)
          .put("status", m.status)
          .put("parameter_count", m.parameterCount)
      )
    }
    arr.toString()
  }

  fun createTrainingModel(
    projectId: String,
    name: String,
    framework: String,
    architectureType: String,
    inputDim: Int,
    outputDim: Int,
    hiddenUnitsJson: String,
    lossFunction: String,
    optimizerType: String,
  ): String = runBlocking {
    val ts = trainingService ?: throw IllegalStateException("TrainingService not wired")
    val hiddenArr = JSONArray(hiddenUnitsJson)
    val hidden = List(hiddenArr.length()) { hiddenArr.getInt(it) }
    val layers = TrainingJsonCodec.buildDefaultLayers(architectureType, inputDim, outputDim, hidden)
    val m = ts.createTrainingModel(
      projectId = projectId,
      name = name,
      framework = framework,
      architectureType = architectureType,
      inputDim = inputDim,
      outputDim = outputDim,
      layers = layers,
      lossFunction = lossFunction,
      optimizerType = optimizerType,
      source = EventSource.PYTHON,
    )
    JSONObject().put("id", m.id).put("name", m.name).put("parameter_count", m.parameterCount).toString()
  }

  fun updateTrainingJobProgress(
    jobId: String,
    epoch: Int,
    totalEpochs: Int,
    trainLoss: Double,
    valLoss: Double,
    trainAcc: Double,
    valAcc: Double,
    lr: Double,
    logLine: String,
  ) = runBlocking {
    trainingService?.updatePythonTrainingProgress(
      jobId, epoch, totalEpochs, trainLoss, valLoss, trainAcc, valAcc, lr, logLine,
    )
  }

  fun isTrainingStopRequested(jobId: String): Boolean =
    trainingService?.isStopRequested(jobId) ?: false

  fun saveTrainingCheckpointFromPython(
    trainingModelId: String,
    jobId: String,
    epoch: Int,
    checkpointJson: String,
    trainLoss: Double,
    valLoss: Double,
    valAcc: Double,
    isBest: Boolean,
  ): String = runBlocking {
    val ts = trainingService ?: throw IllegalStateException("TrainingService not wired")
    val ckpt = ts.saveCheckpointFromPython(
      trainingModelId, jobId, epoch, checkpointJson, trainLoss, valLoss, valAcc, isBest,
    )
    JSONObject().put("id", ckpt.id).put("epoch", ckpt.epoch).put("is_best", ckpt.isBest).toString()
  }

  private fun modelToJson(m: com.example.execlab.core.database.ModelEntity): JSONObject = JSONObject().apply {
    put("id", m.id)
    put("project_id", m.projectId)
    put("name", m.name)
    put("format", m.format)
    put("size_bytes", m.fileSizeBytes)
    put("sha256", m.sha256)
    put("runtime_version", m.runtimeVersion)
    put("selected_backend", m.selectedBackend)
    put("load_status", m.loadStatus)
    put("validation_status", m.validationStatus)
    put("methods", JSONArray(m.methodsJson))
    put("revision", m.revision)
  }
}

private suspend fun AppStateRepository.hardwareProfileOrInspect(hw: HardwareService) =
  hw.hardwareProfile.value ?: hw.inspectHardware(EventSource.PYTHON)
