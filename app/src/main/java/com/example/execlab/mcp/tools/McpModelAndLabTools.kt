package com.example.execlab.mcp.tools

import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.ModelFormat
import com.example.execlab.core.common.TensorDtype
import com.example.execlab.core.filesystem.FilesystemService
import com.example.execlab.core.jobmanager.JobService
import com.example.execlab.core.permissions.SecurityService
import com.example.execlab.data.repositories.AppStateRepository
import com.example.execlab.executorch.hardware.HardwareService
import com.example.execlab.feature.datasets.DatasetService
import com.example.execlab.feature.experiments.ExperimentService
import com.example.execlab.mcp.registry.McpToolDefinition
import com.example.execlab.mcp.registry.jsonSchema
import com.example.execlab.mcp.registry.prop
import com.example.execlab.model.benchmarking.BenchmarkService
import com.example.execlab.model.inference.InferenceService
import com.example.execlab.model.registry.ModelService
import com.example.execlab.model.tensor.NpyCodec
import com.example.execlab.model.tensor.TensorService
import com.example.execlab.runtime.RuntimeInputSpec
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

class McpModelAndLabTools(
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
) {
  private fun resolveProjectId(args: JSONObject): String =
    args.optString("project_id").takeIf { it.isNotBlank() }
      ?: stateRepository.activeProjectId.value
      ?: throw IllegalArgumentException("No active project")

  fun buildTools(): List<McpToolDefinition> = listOf(
    // ---- Model Tools (Part VIII 9.4) ----
    McpToolDefinition(
      name = "model.import",
      category = "model",
      description = "Import a model artifact (.weights.json, .zip bundle, .npy, .py, .pt) into the central registry.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Workspace relative or absolute path"), "name" to prop("string", "Display name"), "description" to prop("string", "Description")), required = listOf("path")),
    ) { args ->
      val pid = resolveProjectId(args)
      val rawPath = args.getString("path")
      val file = if (rawPath.startsWith("/")) File(rawPath) else filesystemService.resolveSafePath(pid, rawPath)
      val m = modelService.importModel(pid, file, args.optString("name").takeIf { it.isNotBlank() }, args.optString("description", ""), EventSource.MCP)
      modelJson(m)
    },
    McpToolDefinition(
      name = "model.list",
      category = "model",
      description = "List all models in the central registry.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      JSONObject().put("models", JSONArray(modelService.listModels().map { modelJson(it) }))
    },
    McpToolDefinition(
      name = "model.inspect",
      category = "model",
      description = "Inspect model metadata, validation, methods, and backend configuration.",
      inputSchema = jsonSchema(mapOf("model_id" to prop("string", "Model ID or name")), required = listOf("model_id")),
    ) { args ->
      val m = modelService.getModel(args.getString("model_id")) ?: throw IllegalArgumentException("Model not found")
      modelJson(m)
    },
    McpToolDefinition(
      name = "model.validate",
      category = "model",
      description = "Validate a model artifact header and runtime compatibility.",
      inputSchema = jsonSchema(mapOf("model_id" to prop("string", "Model ID")), required = listOf("model_id")),
    ) { args ->
      modelJson(modelService.validateModel(args.getString("model_id"), EventSource.MCP))
    },
    McpToolDefinition(
      name = "model.get_methods",
      category = "model",
      description = "Get callable method names exposed by a model.",
      inputSchema = jsonSchema(mapOf("model_id" to prop("string", "Model ID")), required = listOf("model_id")),
    ) { args ->
      val m = modelService.getModel(args.getString("model_id")) ?: throw IllegalArgumentException("Model not found")
      JSONObject().put("model_id", m.id).put("methods", JSONArray(m.methodsJson))
    },
    McpToolDefinition(
      name = "model.get_schema",
      category = "model",
      description = "Get input and output schemas for a model.",
      inputSchema = jsonSchema(mapOf("model_id" to prop("string", "Model ID")), required = listOf("model_id")),
    ) { args ->
      val m = modelService.getModel(args.getString("model_id")) ?: throw IllegalArgumentException("Model not found")
      JSONObject().put("model_id", m.id).put("inputs", JSONArray(m.inputSchemasJson)).put("outputs", JSONArray(m.outputSchemasJson))
    },
    McpToolDefinition(
      name = "model.load",
      category = "model",
      description = "Load a Burn weights model or portable bundle into memory.",
      inputSchema = jsonSchema(mapOf("model_id" to prop("string", "Model ID")), required = listOf("model_id")),
    ) { args ->
      modelJson(modelService.loadModel(args.getString("model_id"), EventSource.MCP))
    },
    McpToolDefinition(
      name = "model.unload",
      category = "model",
      description = "Unload a loaded model from memory.",
      inputSchema = jsonSchema(mapOf("model_id" to prop("string", "Model ID")), required = listOf("model_id")),
    ) { args ->
      modelJson(modelService.unloadModel(args.getString("model_id"), EventSource.MCP))
    },
    McpToolDefinition(
      name = "model.update_config",
      category = "model",
      description = "Update model backend configuration, name, or description (reflects live in UI).",
      inputSchema = jsonSchema(mapOf("model_id" to prop("string", "Model ID"), "backend" to prop("string", "auto|xnnpack|vulkan|cpu_ref"), "name" to prop("string", "New name"), "expected_revision" to prop("integer", "Revision")), required = listOf("model_id")),
    ) { args ->
      val backend = args.optString("backend").takeIf { it.isNotBlank() }?.let { b ->
        BackendType.entries.firstOrNull { it.wireName.equals(b, true) }
      }
      val rev = if (args.has("expected_revision")) args.getLong("expected_revision") else null
      modelJson(
        modelService.updateModelConfiguration(
          modelId = args.getString("model_id"),
          selectedBackend = backend,
          newName = args.optString("name").takeIf { it.isNotBlank() },
          expectedRevision = rev,
          source = EventSource.MCP,
        )
      )
    },
    McpToolDefinition(
      name = "model.remove",
      category = "model",
      description = "Remove a model from the registry.",
      inputSchema = jsonSchema(mapOf("model_id" to prop("string", "Model ID")), required = listOf("model_id")),
    ) { args ->
      JSONObject().put("removed", modelService.removeModel(args.getString("model_id"), EventSource.MCP))
    },
    McpToolDefinition(
      name = "model.compare",
      category = "model",
      description = "Compare two models by size, format, backend, and hash.",
      inputSchema = jsonSchema(mapOf("model_a_id" to prop("string", "Model A"), "model_b_id" to prop("string", "Model B")), required = listOf("model_a_id", "model_b_id")),
    ) { args ->
      val a = modelService.getModel(args.getString("model_a_id")) ?: throw IllegalArgumentException("Model A not found")
      val b = modelService.getModel(args.getString("model_b_id")) ?: throw IllegalArgumentException("Model B not found")
      modelService.compareModels(a, b)
    },

    // ---- Inference Tools (Part VIII 9.5) ----
    McpToolDefinition(
      name = "inference.run",
      category = "inference",
      description = "Run Burn Vulkan/Flex/XNNPACK inference with structured tensor or scalar inputs.",
      inputSchema = jsonSchema(
        mapOf(
          "model_id" to prop("string", "Model ID or name"),
          "method" to prop("string", "Method name (default: forward)"),
          "backend" to prop("string", "Requested backend"),
          "inputs" to prop("array", "Array of input specs {name, tensor_id | shape+dtype+values}"),
          "session_id" to prop("string", "Optional stateful session ID"),
        ),
        required = listOf("model_id"),
      ),
    ) { args ->
      val specs = parseInputSpecs(args.optJSONArray("inputs"))
      val backend = BackendType.entries.firstOrNull { it.wireName.equals(args.optString("backend", "auto"), true) } ?: BackendType.AUTO
      val res = inferenceService.runInference(
        modelIdOrName = args.getString("model_id"),
        methodName = args.optString("method", "forward"),
        backend = backend,
        inputs = specs,
        sessionId = args.optString("session_id").takeIf { it.isNotBlank() },
        source = EventSource.MCP,
      )
      inferenceResultJson(res)
    },
    McpToolDefinition(
      name = "inference.prepare",
      category = "inference",
      description = "Validate, load, and return expected input/output schemas to prepare inference.",
      inputSchema = jsonSchema(mapOf("model_id" to prop("string", "Model ID or name"), "method" to prop("string", "Method name")), required = listOf("model_id")),
    ) { args ->
      val modelId = args.getString("model_id")
      val loaded = modelService.loadModel(modelId, EventSource.MCP)
      JSONObject().apply {
        put("model_id", loaded.id)
        put("name", loaded.name)
        put("load_status", loaded.loadStatus)
        put("selected_backend", loaded.selectedBackend)
        put("methods", JSONArray(loaded.methodsJson))
        put("input_schemas", JSONArray(loaded.inputSchemasJson))
        put("output_schemas", JSONArray(loaded.outputSchemasJson))
      }
    },
    McpToolDefinition(
      name = "inference.batch",
      category = "inference",
      description = "Run a batch inference job asynchronously.",
      inputSchema = jsonSchema(mapOf("model_id" to prop("string", "Model ID"), "method" to prop("string", "Method"), "backend" to prop("string", "Backend"), "batches" to prop("array", "List of input arrays")), required = listOf("model_id", "batches")),
    ) { args ->
      val batchesArr = args.getJSONArray("batches")
      val batches = List(batchesArr.length()) { i -> parseInputSpecs(batchesArr.getJSONArray(i)) }
      val backend = BackendType.entries.firstOrNull { it.wireName.equals(args.optString("backend", "auto"), true) } ?: BackendType.AUTO
      val job = inferenceService.runBatchInferenceJob(args.getString("model_id"), args.optString("method", "forward"), backend, batches, EventSource.MCP)
      JSONObject().put("job_id", job.id).put("status", job.status)
    },
    McpToolDefinition(
      name = "inference.run_batch",
      category = "inference",
      description = "Run batch inference over explicit batches OR rows from a dataset_id.",
      inputSchema = jsonSchema(
        mapOf(
          "model_id" to prop("string", "Model ID"),
          "dataset_id" to prop("string", "Optional dataset ID to draw rows from"),
          "limit" to prop("integer", "Max rows when using dataset_id"),
          "method" to prop("string", "Method"),
          "backend" to prop("string", "Backend"),
          "batches" to prop("array", "Explicit list of input arrays"),
        ),
        required = listOf("model_id"),
      ),
    ) { args ->
      val backend = BackendType.entries.firstOrNull { it.wireName.equals(args.optString("backend", "auto"), true) } ?: BackendType.AUTO
      val batches = if (args.has("batches")) {
        val batchesArr = args.getJSONArray("batches")
        List(batchesArr.length()) { i -> parseInputSpecs(batchesArr.getJSONArray(i)) }
      } else {
        val did = args.optString("dataset_id").takeIf { it.isNotBlank() }
          ?: throw IllegalArgumentException("Provide either 'batches' or 'dataset_id'")
        val limit = args.optInt("limit", 16).coerceIn(1, 256)
        val preview = datasetService.previewDataset(did, offset = 0, limit = limit)
        require(preview.rows.isNotEmpty()) { "Dataset has no rows" }
        preview.rows.map { row ->
          val floats = row.mapNotNull { it.toFloatOrNull() }.ifEmpty { listOf(0.0f) }
          listOf(
            RuntimeInputSpec(
              name = "input_0",
              dtype = TensorDtype.FLOAT32,
              shape = listOf(1L, floats.size.toLong()),
              rawLittleEndianBytes = NpyCodec.floatsToBytes(floats.toFloatArray()),
            )
          )
        }
      }
      val job = inferenceService.runBatchInferenceJob(args.getString("model_id"), args.optString("method", "forward"), backend, batches, EventSource.MCP)
      JSONObject().put("job_id", job.id).put("status", job.status).put("items", batches.size)
    },
    McpToolDefinition(
      name = "inference.get_result",
      category = "inference",
      description = "Retrieve a recent inference result by run_id (defaults to latest).",
      inputSchema = jsonSchema(mapOf("run_id" to prop("string", "Optional inference run_id"))),
    ) { args ->
      val runId = args.optString("run_id").takeIf { it.isNotBlank() }
      val res = if (runId == null) {
        inferenceService.lastResult.value ?: throw IllegalArgumentException("No inference results recorded yet")
      } else {
        inferenceService.inferenceHistory.value.firstOrNull { it.runId == runId }
          ?: throw IllegalArgumentException("Inference run not found: $runId")
      }
      inferenceResultJson(res)
    },
    McpToolDefinition(
      name = "inference.inspect_output",
      category = "inference",
      description = "Inspect detailed tensor/scalar statistics and preview values of an inference output.",
      inputSchema = jsonSchema(mapOf("run_id" to prop("string", "Optional inference run_id"), "output_index" to prop("integer", "Output index (default 0)"))),
    ) { args ->
      val runId = args.optString("run_id").takeIf { it.isNotBlank() }
      val res = if (runId == null) {
        inferenceService.lastResult.value ?: throw IllegalArgumentException("No inference results recorded yet")
      } else {
        inferenceService.inferenceHistory.value.firstOrNull { it.runId == runId }
          ?: throw IllegalArgumentException("Inference run not found: $runId")
      }
      val idx = args.optInt("output_index", 0)
      val item = res.outputs.firstOrNull { it.index == idx }
        ?: throw IllegalArgumentException("Output index $idx not found")
      JSONObject().apply {
        put("run_id", res.runId)
        put("index", item.index)
        put("kind", item.kind)
        put("scalar_value", item.scalarValue)
        put("diff_from_previous_max_abs", item.diffFromPreviousMaxAbs)
        item.tensorEntity?.let { t ->
          put("tensor_id", t.id)
          put("shape", JSONArray(t.shapeJson))
          put("dtype", t.dtype)
          put("min", t.minVal)
          put("max", t.maxVal)
          put("mean", t.meanVal)
          put("std", t.stdVal)
          put("preview", JSONArray(t.previewJson))
        }
      }
    },
    McpToolDefinition(
      name = "inference.stream_start",
      category = "inference",
      description = "Start a streaming inference job.",
      inputSchema = jsonSchema(mapOf("model_id" to prop("string", "Model ID"), "method" to prop("string", "Method"), "backend" to prop("string", "Backend"), "interval_ms" to prop("integer", "Interval"), "max_steps" to prop("integer", "Max steps")), required = listOf("model_id")),
    ) { args ->
      val specs = parseInputSpecs(args.optJSONArray("inputs"))
      val backend = BackendType.entries.firstOrNull { it.wireName.equals(args.optString("backend", "auto"), true) } ?: BackendType.AUTO
      val job = inferenceService.startStreamingInference(
        modelId = args.getString("model_id"),
        methodName = args.optString("method", "forward"),
        backend = backend,
        inputsProvider = { specs },
        intervalMs = args.optLong("interval_ms", 500L),
        maxSteps = args.optInt("max_steps", 20),
        source = EventSource.MCP,
      )
      JSONObject().put("job_id", job.id).put("status", job.status)
    },
    McpToolDefinition(
      name = "inference.stream_stop",
      category = "inference",
      description = "Stop an active streaming inference job.",
      inputSchema = jsonSchema(mapOf("job_id" to prop("string", "Stream job ID")), required = listOf("job_id")),
    ) { args ->
      JSONObject().put("stopped", inferenceService.stopStreaming(args.getString("job_id"), EventSource.MCP))
    },
    McpToolDefinition(
      name = "inference.session_create",
      category = "inference",
      description = "Create a stateful inference session.",
      inputSchema = jsonSchema(mapOf("model_id" to prop("string", "Model ID"), "method" to prop("string", "Method"), "backend" to prop("string", "Backend")), required = listOf("model_id")),
    ) { args ->
      val backend = BackendType.entries.firstOrNull { it.wireName.equals(args.optString("backend", "auto"), true) } ?: BackendType.AUTO
      val s = inferenceService.createSession(args.getString("model_id"), args.optString("method", "forward"), backend)
      JSONObject().put("session_id", s.sessionId).put("model_id", s.modelId)
    },
    McpToolDefinition(
      name = "inference.session_reset",
      category = "inference",
      description = "Reset a stateful inference session.",
      inputSchema = jsonSchema(mapOf("session_id" to prop("string", "Session ID")), required = listOf("session_id")),
    ) { args ->
      val s = inferenceService.resetSession(args.getString("session_id"))
      JSONObject().put("reset", s != null)
    },
    McpToolDefinition(
      name = "inference.session_inspect",
      category = "inference",
      description = "Inspect a stateful inference session.",
      inputSchema = jsonSchema(mapOf("session_id" to prop("string", "Session ID")), required = listOf("session_id")),
    ) { args ->
      val s = inferenceService.inspectSession(args.getString("session_id")) ?: throw IllegalArgumentException("Session not found")
      JSONObject().put("session_id", s.sessionId).put("step_count", s.stepCount).put("last_latency_ms", s.lastLatencyMs).put("last_backend", s.lastActualBackend)
    },
    McpToolDefinition(
      name = "inference.cancel",
      category = "inference",
      description = "Cancel an inference job.",
      inputSchema = jsonSchema(mapOf("job_id" to prop("string", "Job ID")), required = listOf("job_id")),
    ) { args ->
      JSONObject().put("cancelled", jobService.cancelJob(args.getString("job_id"), EventSource.MCP))
    },

    // ---- Tensor Tools (Part VIII 9.6) ----
    McpToolDefinition(
      name = "tensor.create",
      category = "tensor",
      description = "Create a tensor with zeros, ones, random, normal, range, or explicit values.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "name" to prop("string", "Tensor name"), "shape" to prop("array", "Dimensions"), "dtype" to prop("string", "float32|int32|int64|..."), "mode" to prop("string", "zeros|ones|random|normal|range|values"), "values" to prop("array", "Optional flat values"), "seed" to prop("integer", "Optional RNG seed")), required = listOf("name", "shape")),
    ) { args ->
      val pid = resolveProjectId(args)
      val shapeArr = args.getJSONArray("shape")
      val shape = List(shapeArr.length()) { shapeArr.getLong(it) }
      val dtype = TensorDtype.fromWire(args.optString("dtype", "float32"))
      val valsArr = args.optJSONArray("values")
      val t = if (valsArr != null) {
        val doubles = DoubleArray(valsArr.length()) { valsArr.getDouble(it) }
        tensorService.createTensorFromDoubles(pid, args.getString("name"), shape, dtype, doubles, EventSource.MCP)
      } else {
        tensorService.createInitializedTensor(
          projectId = pid,
          name = args.getString("name"),
          shape = shape,
          dtype = dtype,
          mode = args.optString("mode", "zeros"),
          seed = if (args.has("seed")) args.getLong("seed") else null,
          source = EventSource.MCP,
        )
      }
      tensorJson(t)
    },
    McpToolDefinition(
      name = "tensor.inspect",
      category = "tensor",
      description = "Inspect tensor shape, dtype, statistics, and preview.",
      inputSchema = jsonSchema(mapOf("tensor_id" to prop("string", "Tensor ID")), required = listOf("tensor_id")),
    ) { args ->
      val t = tensorService.getTensor(args.getString("tensor_id")) ?: throw IllegalArgumentException("Tensor not found")
      tensorJson(t)
    },
    McpToolDefinition(
      name = "tensor.transform",
      category = "tensor",
      description = "Transform a tensor (reshape, scale, abs, relu, normalize, cast).",
      inputSchema = jsonSchema(mapOf("tensor_id" to prop("string", "Tensor ID"), "operation" to prop("string", "Operation"), "new_shape" to prop("array", "Optional shape"), "scale" to prop("number", "Scale factor")), required = listOf("tensor_id", "operation")),
    ) { args ->
      val newShape = args.optJSONArray("new_shape")?.let { a -> List(a.length()) { a.getLong(it) } }
      val t = tensorService.transformTensor(args.getString("tensor_id"), args.getString("operation"), newShape, args.optDouble("scale", 1.0), source = EventSource.MCP)
      tensorJson(t)
    },
    McpToolDefinition(
      name = "tensor.compare",
      category = "tensor",
      description = "Compare two tensors numerically (maxAbsDiff, meanAbsDiff, RMSE).",
      inputSchema = jsonSchema(mapOf("tensor_a_id" to prop("string", "Tensor A"), "tensor_b_id" to prop("string", "Tensor B")), required = listOf("tensor_a_id", "tensor_b_id")),
    ) { args ->
      val diff = tensorService.compareTensors(args.getString("tensor_a_id"), args.getString("tensor_b_id"))
      JSONObject().put("shape_match", diff.shapeMatch).put("max_abs_diff", diff.maxAbsDiff).put("mean_abs_diff", diff.meanAbsDiff).put("rmse", diff.rmse)
    },
    McpToolDefinition(
      name = "tensor.load",
      category = "tensor",
      description = "Load a .npy file from workspace into the Tensor Lab.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Relative .npy path"), "name" to prop("string", "Tensor name")), required = listOf("path")),
    ) { args ->
      val pid = resolveProjectId(args)
      val file = filesystemService.resolveSafePath(pid, args.getString("path"))
      tensorJson(tensorService.importNpyFile(pid, file, args.optString("name").takeIf { it.isNotBlank() }, EventSource.MCP))
    },
    McpToolDefinition(
      name = "tensor.save",
      category = "tensor",
      description = "Export a tensor as a .npy file in the project workspace.",
      inputSchema = jsonSchema(mapOf("tensor_id" to prop("string", "Tensor ID"), "project_id" to prop("string", "Project ID"), "path" to prop("string", "Relative .npy path")), required = listOf("tensor_id", "path")),
    ) { args ->
      val outPath = tensorService.exportNpyToProject(args.getString("tensor_id"), resolveProjectId(args), args.getString("path"), EventSource.MCP)
      JSONObject().put("saved_path", outPath)
    },

    // ---- Dataset Tools (Part VIII 9.7) ----
    McpToolDefinition(
      name = "dataset.import",
      category = "dataset",
      description = "Import a dataset (.csv, .json, .npy, .npz) from workspace.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Relative path"), "name" to prop("string", "Dataset name")), required = listOf("path")),
    ) { args ->
      val pid = resolveProjectId(args)
      val file = filesystemService.resolveSafePath(pid, args.getString("path"))
      val d = datasetService.importDataset(pid, file, args.optString("name").takeIf { it.isNotBlank() }, EventSource.MCP)
      JSONObject().put("id", d.id).put("name", d.name).put("format", d.format).put("rows", d.rowCount).put("columns", d.columnCount)
    },
    McpToolDefinition(
      name = "dataset.list",
      category = "dataset",
      description = "List all datasets.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      JSONObject().put("datasets", JSONArray(stateRepository.datasets.value.map {
        JSONObject().put("id", it.id).put("name", it.name).put("format", it.format).put("rows", it.rowCount).put("columns", it.columnCount)
      }))
    },
    McpToolDefinition(
      name = "dataset.inspect",
      category = "dataset",
      description = "Inspect dataset schema and summary.",
      inputSchema = jsonSchema(mapOf("dataset_id" to prop("string", "Dataset ID")), required = listOf("dataset_id")),
    ) { args ->
      val d = datasetService.getDataset(args.getString("dataset_id")) ?: throw IllegalArgumentException("Dataset not found")
      JSONObject().put("id", d.id).put("name", d.name).put("format", d.format).put("rows", d.rowCount).put("schema", JSONArray(d.schemaJson)).put("summary", JSONObject(d.summaryJson))
    },
    McpToolDefinition(
      name = "dataset.create",
      category = "dataset",
      description = "Create a new structured dataset (CSV, JSONL, JSON, or TXT) from headers and rows.",
      inputSchema = jsonSchema(
        mapOf(
          "project_id" to prop("string", "Project ID"),
          "name" to prop("string", "Dataset name"),
          "format" to prop("string", "csv|jsonl|json|txt"),
          "headers" to prop("array", "Column headers"),
          "rows" to prop("array", "2D array of row strings"),
        ),
        required = listOf("name", "headers", "rows"),
      ),
    ) { args ->
      val hArr = args.getJSONArray("headers")
      val rArr = args.getJSONArray("rows")
      val headers = List(hArr.length()) { hArr.getString(it) }
      val rows = List(rArr.length()) { i ->
        val r = rArr.getJSONArray(i)
        List(r.length()) { j -> r.optString(j, "") }
      }
      val d = datasetService.createDatasetFromSpec(
        projectId = resolveProjectId(args),
        name = args.getString("name"),
        format = args.optString("format", "csv"),
        headers = headers,
        rows = rows,
        source = EventSource.MCP,
      )
      JSONObject().put("id", d.id).put("name", d.name).put("format", d.format).put("rows", d.rowCount).put("columns", d.columnCount)
    },
    McpToolDefinition(
      name = "dataset.read",
      category = "dataset",
      description = "Read and optionally filter rows from a dataset.",
      inputSchema = jsonSchema(mapOf("dataset_id" to prop("string", "Dataset ID"), "offset" to prop("integer", "Offset"), "limit" to prop("integer", "Limit"), "search_query" to prop("string", "Optional filter query")), required = listOf("dataset_id")),
    ) { args ->
      val p = datasetService.previewDataset(
        datasetId = args.getString("dataset_id"),
        offset = args.optInt("offset", 0),
        limit = args.optInt("limit", 50),
        searchQuery = args.optString("search_query", ""),
      )
      JSONObject()
        .put("dataset_id", p.datasetId)
        .put("headers", JSONArray(p.headers))
        .put("total_rows", p.totalRows)
        .put("filtered_rows", p.filteredRows)
        .put("rows", JSONArray(p.rows.map { JSONArray(it) }))
    },
    McpToolDefinition(
      name = "dataset.write",
      category = "dataset",
      description = "Update rows and headers in an editable dataset in-place (increments revision and creates snapshot).",
      inputSchema = jsonSchema(mapOf("dataset_id" to prop("string", "Dataset ID"), "headers" to prop("array", "Column headers"), "rows" to prop("array", "2D array of row strings")), required = listOf("dataset_id", "headers", "rows")),
    ) { args ->
      val hArr = args.getJSONArray("headers")
      val rArr = args.getJSONArray("rows")
      val headers = List(hArr.length()) { hArr.getString(it) }
      val rows = List(rArr.length()) { i ->
        val r = rArr.getJSONArray(i)
        List(r.length()) { j -> r.optString(j, "") }
      }
      val updated = datasetService.updateDatasetRows(args.getString("dataset_id"), headers, rows, EventSource.MCP)
      JSONObject().put("id", updated.id).put("name", updated.name).put("rows", updated.rowCount).put("columns", updated.columnCount).put("revision", updated.revision)
    },
    McpToolDefinition(
      name = "dataset.preview",
      category = "dataset",
      description = "Preview rows of a dataset.",
      inputSchema = jsonSchema(mapOf("dataset_id" to prop("string", "Dataset ID"), "offset" to prop("integer", "Offset"), "limit" to prop("integer", "Limit")), required = listOf("dataset_id")),
    ) { args ->
      val p = datasetService.previewDataset(args.getString("dataset_id"), args.optInt("offset", 0), args.optInt("limit", 25))
      JSONObject().put("headers", JSONArray(p.headers)).put("total_rows", p.totalRows).put("rows", JSONArray(p.rows.map { JSONArray(it) }))
    },
    McpToolDefinition(
      name = "dataset.transform",
      category = "dataset",
      description = "Transform a CSV dataset (shuffle, head, reverse).",
      inputSchema = jsonSchema(mapOf("dataset_id" to prop("string", "Dataset ID"), "operation" to prop("string", "shuffle|head|reverse"), "param" to prop("integer", "Parameter")), required = listOf("dataset_id", "operation")),
    ) { args ->
      val d = datasetService.transformDataset(args.getString("dataset_id"), args.getString("operation"), args.optInt("param", 100), EventSource.MCP)
      JSONObject().put("id", d.id).put("name", d.name).put("rows", d.rowCount)
    },
    McpToolDefinition(
      name = "dataset.split",
      category = "dataset",
      description = "Split a CSV dataset into train, val, and test splits.",
      inputSchema = jsonSchema(mapOf("dataset_id" to prop("string", "Dataset ID"), "train_ratio" to prop("number", "Train ratio"), "val_ratio" to prop("number", "Val ratio")), required = listOf("dataset_id")),
    ) { args ->
      val splits = datasetService.splitDataset(args.getString("dataset_id"), args.optDouble("train_ratio", 0.8), args.optDouble("val_ratio", 0.1), EventSource.MCP)
      JSONObject().put("splits", JSONArray(splits.map { JSONObject().put("id", it.id).put("name", it.name).put("rows", it.rowCount) }))
    },
    McpToolDefinition(
      name = "dataset.export",
      category = "dataset",
      description = "Export a dataset back into the project workspace.",
      inputSchema = jsonSchema(mapOf("dataset_id" to prop("string", "Dataset ID"), "path" to prop("string", "Target path")), required = listOf("dataset_id", "path")),
    ) { args ->
      val path = datasetService.exportToProject(args.getString("dataset_id"), args.getString("path"), EventSource.MCP)
      JSONObject().put("exported_path", path)
    },

    // ---- Hardware Tools (Part VIII 9.8) ----
    McpToolDefinition(
      name = "hardware.inspect",
      category = "hardware",
      description = "Inspect device CPU, GPU, Vulkan, delegates, and memory.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      val hw = hardwareService.inspectHardware(EventSource.MCP)
      JSONObject().put("device_model", hw.deviceModel).put("abi", hw.primaryAbi).put("cores", hw.cpuCores).put("gpu", hw.gpuRenderer).put("vulkan", hw.vulkanSupported).put("vulkan_version", hw.vulkanVersionString).put("avail_ram_mb", hw.availableRamMb)
    },
    McpToolDefinition(
      name = "hardware.backends",
      category = "hardware",
      description = "List execution backends distinguishing hardware detection vs compiled runtime delegate.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      val hw = hardwareService.hardwareProfile.value ?: hardwareService.inspectHardware(EventSource.MCP)
      JSONObject().put("backends", JSONArray(hw.availableBackends.map {
        JSONObject().put("id", it.backend.wireName).put("display", it.backend.displayName).put("hardware_present", it.hardwarePresent).put("compiled_in", it.runtimeDelegateCompiledIn).put("note", it.note)
      }))
    },
    McpToolDefinition(
      name = "hardware.get_backends",
      category = "hardware",
      description = "Get 4-tier backend capability truth table (hardware available vs compiled runtime delegate).",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      val hw = hardwareService.hardwareProfile.value ?: hardwareService.inspectHardware(EventSource.MCP)
      JSONObject().put("backends", JSONArray(hw.availableBackends.map {
        JSONObject()
          .put("id", it.backend.wireName)
          .put("display_name", it.backend.displayName)
          .put("device_available", it.hardwarePresent)
          .put("runtime_delegate_compiled_in", it.runtimeDelegateCompiledIn)
          .put("note", it.note)
      }))
    },
    McpToolDefinition(
      name = "hardware.get_runtime_info",
      category = "hardware",
      description = "Get consolidated hardware, Python/NumPy, Rust Burn (WGPU Vulkan / Flex), and active backend runtime info.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      val hw = hardwareService.hardwareProfile.value ?: hardwareService.inspectHardware(EventSource.MCP)
      val rt = stateRepository.runtimeStatus.value
      JSONObject().apply {
        put("device_model", hw.deviceModel)
        put("api_level", hw.apiLevel)
        put("primary_abi", hw.primaryAbi)
        put("cpu_cores", hw.cpuCores)
        put("gpu_renderer", hw.gpuRenderer)
        put("vulkan_supported", hw.vulkanSupported)
        put("vulkan_version", hw.vulkanVersionString)
        put("available_ram_mb", hw.availableRamMb)
        put("total_ram_mb", hw.totalRamMb)
        put("python_ready", rt.pythonReady)
        put("python_version", rt.pythonVersion)
        put("numpy_available", rt.numpyAvailable)
        put("numpy_version", rt.numpyVersion)
        put("burn_native_loaded", rt.burnNativeLoaded)
        put("burn_version", rt.burnVersion)
        put("vulkan_enabled", rt.vulkanEnabled)
        put("vulkan_hardware_supported", rt.vulkanHardwareSupported)
        put("vulkan_wgpu_ready", rt.vulkanWgpuReady)
        put("active_backend", rt.activeBackend)
      }
    },
    McpToolDefinition(
      name = "hardware.compatibility",
      category = "hardware",
      description = "Return the verified Rust Burn / XNNPACK / Chaquopy arm64-v8a compatibility matrix.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      val hw = hardwareService.hardwareProfile.value ?: hardwareService.inspectHardware(EventSource.MCP)
      JSONObject(hw.compatibilityMatrix)
    },
    McpToolDefinition(
      name = "hardware.telemetry",
      category = "hardware",
      description = "Read live thermal zones and available memory.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      val hw = hardwareService.inspectHardware(EventSource.MCP)
      JSONObject().put("available_ram_mb", hw.availableRamMb).put("thermals", JSONArray(hw.thermalReadings.map {
        JSONObject().put("zone", it.zoneName).put("celsius", it.celsius)
      }))
    },
    McpToolDefinition(
      name = "hardware.benchmark",
      category = "hardware",
      description = "Run a latency/throughput benchmark on a Burn weights or bundle model.",
      inputSchema = jsonSchema(mapOf("model_id" to prop("string", "Model ID"), "method" to prop("string", "Method"), "backend" to prop("string", "Backend"), "warmup_runs" to prop("integer", "Warmup runs"), "measured_runs" to prop("integer", "Measured runs"), "inputs" to prop("array", "Input specs")), required = listOf("model_id")),
    ) { args ->
      val specs = parseInputSpecs(args.optJSONArray("inputs")).ifEmpty {
        listOf(RuntimeInputSpec("input_0", TensorDtype.FLOAT32, listOf(1, 4), rawLittleEndianBytes = NpyCodec.floatsToBytes(floatArrayOf(0.1f, 0.2f, 0.3f, 0.4f))))
      }
      val backend = BackendType.entries.firstOrNull { it.wireName.equals(args.optString("backend", "auto"), true) } ?: BackendType.AUTO
      val bmk = benchmarkService.runBenchmark(args.getString("model_id"), args.optString("method", "forward"), backend, specs, args.optInt("warmup_runs", 3), args.optInt("measured_runs", 15), EventSource.MCP)
      JSONObject().put("id", bmk.id).put("actual_backend", bmk.actualBackend).put("median_ms", bmk.medianLatencyMs).put("p90_ms", bmk.p90LatencyMs).put("p95_ms", bmk.p95LatencyMs).put("throughput_ips", bmk.throughputPerSec).put("fallback", bmk.fallbackOccurred)
    },
    McpToolDefinition(
      name = "hardware.compare",
      category = "hardware",
      description = "Compare stored benchmarks for a model.",
      inputSchema = jsonSchema(mapOf("model_id" to prop("string", "Model ID")), required = listOf("model_id")),
    ) { args ->
      val list = benchmarkService.getBenchmarksForModel(args.getString("model_id"))
      JSONObject().put("benchmarks", JSONArray(list.map {
        JSONObject().put("id", it.id).put("requested", it.requestedBackend).put("actual", it.actualBackend).put("median_ms", it.medianLatencyMs).put("p95_ms", it.p95LatencyMs)
      }))
    },

    // ---- Experiment Tools (Part VIII 9.9) ----
    McpToolDefinition(
      name = "experiment.create",
      category = "experiment",
      description = "Create a new experiment record.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "name" to prop("string", "Name"), "notes" to prop("string", "Notes"), "metrics" to prop("object", "Metrics map")), required = listOf("name")),
    ) { args ->
      val exp = experimentService.createExperiment(
        projectId = resolveProjectId(args),
        name = args.getString("name"),
        metricsJson = args.optJSONObject("metrics")?.toString() ?: "{}",
        notes = args.optString("notes", ""),
        source = EventSource.MCP,
      )
      JSONObject().put("id", exp.id).put("name", exp.name)
    },
    McpToolDefinition(
      name = "experiment.list",
      category = "experiment",
      description = "List recorded experiments.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      JSONObject().put("experiments", JSONArray(stateRepository.experiments.value.map {
        JSONObject().put("id", it.id).put("name", it.name).put("latency_ms", it.latencyMs).put("backend", it.backendActual)
      }))
    },
    McpToolDefinition(
      name = "experiment.run",
      category = "experiment",
      description = "Execute a tracked experiment linking model, dataset, parameters, and backend, and record metrics.",
      inputSchema = jsonSchema(
        mapOf(
          "project_id" to prop("string", "Project ID"),
          "name" to prop("string", "Experiment name"),
          "model_id" to prop("string", "Optional model ID"),
          "dataset_id" to prop("string", "Optional dataset ID"),
          "script_path" to prop("string", "Optional Python script path"),
          "backend" to prop("string", "auto|xnnpack|vulkan|cpu_ref"),
          "parameters" to prop("object", "Experiment parameters object"),
          "metrics" to prop("object", "Optional pre-computed metrics"),
          "notes" to prop("string", "Notes"),
        ),
        required = listOf("name"),
      ),
    ) { args ->
      val pid = resolveProjectId(args)
      val name = args.getString("name")
      val modelId = args.optString("model_id").takeIf { it.isNotBlank() }
      val datasetId = args.optString("dataset_id").takeIf { it.isNotBlank() }
      val scriptPath = args.optString("script_path").takeIf { it.isNotBlank() }
      val backend = BackendType.entries.firstOrNull { it.wireName.equals(args.optString("backend", "auto"), true) } ?: BackendType.AUTO
      val params = args.optJSONObject("parameters") ?: JSONObject()
      val metrics = args.optJSONObject("metrics") ?: JSONObject()
      val logs = StringBuilder()

      if (datasetId != null) {
        val ds = datasetService.getDataset(datasetId) ?: throw IllegalArgumentException("Dataset not found: $datasetId")
        metrics.put("dataset_rows", ds.rowCount)
        logs.appendLine("[Dataset] ${ds.name} (${ds.rowCount} rows)")
      }
      var actualBackend = "MCP/Recorded"
      var latencyMs = 0.0
      if (modelId != null) {
        val m = modelService.getModel(modelId) ?: throw IllegalArgumentException("Model not found: $modelId")
        val runnable = m.format == ModelFormat.BURN_WEIGHTS.wireName || m.format == ModelFormat.MODEL_BUNDLE.wireName
        if (runnable) {
          val inf = inferenceService.runInference(
            modelIdOrName = m.id,
            methodName = "forward",
            backend = backend,
            inputs = listOf(RuntimeInputSpec("input_0", TensorDtype.FLOAT32, listOf(1L, 4L), rawLittleEndianBytes = NpyCodec.floatsToBytes(floatArrayOf(0.1f, 0.2f, 0.3f, 0.4f)))),
            source = EventSource.MCP,
          )
          actualBackend = inf.actualBackend
          latencyMs = inf.latencyMs
          metrics.put("latency_ms", inf.latencyMs)
          logs.appendLine("[ComputeRuntime] ${m.name} on $actualBackend (${"%.2f".format(latencyMs)} ms)")
        } else {
          actualBackend = m.format
        }
      }
      val exp = experimentService.createExperiment(
        projectId = pid,
        name = name,
        modelId = modelId,
        datasetId = datasetId,
        scriptPath = scriptPath,
        backendRequested = backend.wireName,
        backendActual = actualBackend,
        latencyMs = latencyMs,
        parametersJson = params.toString(),
        metricsJson = metrics.toString(),
        logsText = logs.toString().trim(),
        notes = args.optString("notes", ""),
        source = EventSource.MCP,
      )
      JSONObject().put("id", exp.id).put("name", exp.name).put("status", exp.status).put("backend_actual", exp.backendActual).put("latency_ms", exp.latencyMs)
    },
    McpToolDefinition(
      name = "experiment.get",
      category = "experiment",
      description = "Get full experiment details.",
      inputSchema = jsonSchema(mapOf("experiment_id" to prop("string", "Experiment ID")), required = listOf("experiment_id")),
    ) { args ->
      val e = experimentService.getExperiment(args.getString("experiment_id")) ?: throw IllegalArgumentException("Experiment not found")
      JSONObject().put("id", e.id).put("name", e.name).put("latency_ms", e.latencyMs).put("backend_actual", e.backendActual).put("metrics", JSONObject(e.metricsJson)).put("notes", e.notes)
    },
    McpToolDefinition(
      name = "experiment.inspect",
      category = "experiment",
      description = "Inspect complete experiment config, parameters, metrics, runtime info, logs, and notes.",
      inputSchema = jsonSchema(mapOf("experiment_id" to prop("string", "Experiment ID")), required = listOf("experiment_id")),
    ) { args ->
      val e = experimentService.getExperiment(args.getString("experiment_id")) ?: throw IllegalArgumentException("Experiment not found")
      JSONObject().apply {
        put("id", e.id)
        put("project_id", e.projectId)
        put("name", e.name)
        put("status", e.status)
        put("model_id", e.modelId ?: JSONObject.NULL)
        put("dataset_id", e.datasetId ?: JSONObject.NULL)
        put("script_path", e.scriptPath ?: JSONObject.NULL)
        put("backend_requested", e.backendRequested)
        put("backend_actual", e.backendActual)
        put("latency_ms", e.latencyMs)
        put("config", runCatching { JSONObject(e.configJson) }.getOrElse { JSONObject() })
        put("parameters", runCatching { JSONObject(e.parametersJson) }.getOrElse { JSONObject() })
        put("metrics", runCatching { JSONObject(e.metricsJson) }.getOrElse { JSONObject() })
        put("runtime_info", runCatching { JSONObject(e.runtimeInfoJson) }.getOrElse { JSONObject() })
        put("logs", e.logsText)
        put("notes", e.notes)
      }
    },
    McpToolDefinition(
      name = "experiment.compare",
      category = "experiment",
      description = "Compare two experiments.",
      inputSchema = jsonSchema(mapOf("experiment_a_id" to prop("string", "Exp A"), "experiment_b_id" to prop("string", "Exp B")), required = listOf("experiment_a_id", "experiment_b_id")),
    ) { args ->
      val a = experimentService.getExperiment(args.getString("experiment_a_id")) ?: throw IllegalArgumentException("Exp A not found")
      val b = experimentService.getExperiment(args.getString("experiment_b_id")) ?: throw IllegalArgumentException("Exp B not found")
      experimentService.compareExperiments(a, b)
    },
    McpToolDefinition(
      name = "experiment.replay",
      category = "experiment",
      description = "Replay an experiment associated with a model.",
      inputSchema = jsonSchema(mapOf("experiment_id" to prop("string", "Experiment ID")), required = listOf("experiment_id")),
    ) { args ->
      val e = experimentService.getExperiment(args.getString("experiment_id")) ?: throw IllegalArgumentException("Experiment not found")
      val mid = e.modelId ?: throw IllegalArgumentException("Experiment has no model_id to replay")
      val res = inferenceService.runInference(
        modelIdOrName = mid,
        methodName = e.methodName ?: "forward",
        backend = BackendType.entries.firstOrNull { it.wireName == e.backendRequested } ?: BackendType.AUTO,
        inputs = listOf(RuntimeInputSpec("input_0", TensorDtype.FLOAT32, listOf(1, 4), rawLittleEndianBytes = NpyCodec.floatsToBytes(floatArrayOf(0.1f, 0.2f, 0.3f, 0.4f)))),
        source = EventSource.MCP,
      )
      inferenceResultJson(res)
    },
    McpToolDefinition(
      name = "experiment.export",
      category = "experiment",
      description = "Export experiment metadata and metrics as JSON to workspace.",
      inputSchema = jsonSchema(mapOf("experiment_id" to prop("string", "Experiment ID"), "path" to prop("string", "Relative JSON path")), required = listOf("experiment_id", "path")),
    ) { args ->
      val path = experimentService.exportExperiment(args.getString("experiment_id"), args.getString("path"), EventSource.MCP)
      JSONObject().put("exported_path", path)
    },

    // ---- Job Tools (Part VIII 9.10) ----
    McpToolDefinition(
      name = "job.list",
      category = "job",
      description = "List active and recent background jobs.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      JSONObject().put("jobs", JSONArray(stateRepository.jobs.value.map {
        JSONObject().put("id", it.id).put("type", it.type).put("title", it.title).put("status", it.status).put("progress", it.progress)
      }))
    },
    McpToolDefinition(
      name = "job.get",
      category = "job",
      description = "Get detailed status and result for a job.",
      inputSchema = jsonSchema(mapOf("job_id" to prop("string", "Job ID")), required = listOf("job_id")),
    ) { args ->
      val j = jobService.getJob(args.getString("job_id")) ?: throw IllegalArgumentException("Job not found")
      JSONObject().put("id", j.id).put("status", j.status).put("progress", j.progress).put("result", j.resultJson).put("error", j.errorMessage)
    },
    McpToolDefinition(
      name = "job.cancel",
      category = "job",
      description = "Cancel a queued or running job.",
      inputSchema = jsonSchema(mapOf("job_id" to prop("string", "Job ID")), required = listOf("job_id")),
    ) { args ->
      JSONObject().put("cancelled", jobService.cancelJob(args.getString("job_id"), EventSource.MCP))
    },
    McpToolDefinition(
      name = "job.logs",
      category = "job",
      description = "Retrieve logs for a job.",
      inputSchema = jsonSchema(mapOf("job_id" to prop("string", "Job ID")), required = listOf("job_id")),
    ) { args ->
      val j = jobService.getJob(args.getString("job_id")) ?: throw IllegalArgumentException("Job not found")
      JSONObject().put("job_id", j.id).put("logs", j.logsText)
    },
    McpToolDefinition(
      name = "job.progress",
      category = "job",
      description = "Get job progress fraction (0.0 - 1.0).",
      inputSchema = jsonSchema(mapOf("job_id" to prop("string", "Job ID")), required = listOf("job_id")),
    ) { args ->
      val j = jobService.getJob(args.getString("job_id")) ?: throw IllegalArgumentException("Job not found")
      JSONObject().put("job_id", j.id).put("status", j.status).put("progress", j.progress)
    },

    // ---- Application State Tools (Part VIII 9.11) ----
    McpToolDefinition(
      name = "app.get_state",
      category = "app",
      description = "Get full reactive application state snapshot.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      val rt = stateRepository.runtimeStatus.value
      JSONObject().apply {
        put("active_project_id", stateRepository.activeProjectId.value)
        put("projects_count", stateRepository.projects.value.size)
        put("models_count", stateRepository.models.value.size)
        put("datasets_count", stateRepository.datasets.value.size)
        put("experiments_count", stateRepository.experiments.value.size)
        put("python_ready", rt.pythonReady)
        put("python_version", rt.pythonVersion)
        put("numpy_available", rt.numpyAvailable)
        put("numpy_version", rt.numpyVersion)
        put("active_backend", rt.activeBackend)
      }
    },
    McpToolDefinition(
      name = "app.get_events",
      category = "app",
      description = "Get recent synchronized application events.",
      inputSchema = jsonSchema(mapOf("limit" to prop("integer", "Max events"))),
    ) { args ->
      val limit = args.optInt("limit", 40)
      JSONObject().put("events", JSONArray(stateRepository.liveEvents.value.take(limit).map { ev ->
        JSONObject().put("id", ev.eventId).put("seq", ev.sequence).put("type", ev.type.name).put("source", ev.source.wireName).put("summary", ev.summary).put("timestamp_ms", ev.timestampMs)
      }))
    },
    McpToolDefinition(
      name = "app.get_capabilities",
      category = "app",
      description = "Get enabled MCP capabilities and security constraints.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      val p = securityService.policy.value
      JSONObject().put("python", p.mcpPythonEnabled).put("filesystem", p.mcpFilesystemEnabled).put("models", p.mcpModelEnabled).put("hardware", p.mcpHardwareEnabled).put("network_default", p.mcpNetworkForPythonDefault)
    },
    McpToolDefinition(
      name = "app.get_diagnostics",
      category = "app",
      description = "Get storage usage, sync diagnostics, and active job counts.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      val s = filesystemService.computeStorageBreakdown()
      JSONObject().put("total_storage_bytes", s.totalBytes).put("projects_bytes", s.projectsBytes).put("models_bytes", s.modelsBytes).put("active_jobs", jobService.activeJobCount.value)
    },
    McpToolDefinition(
      name = "app.get_jobs",
      category = "app",
      description = "Get active and recent jobs across Python, inference, workflows, and benchmarks.",
      inputSchema = jsonSchema(mapOf("limit" to prop("integer", "Max jobs"))),
    ) { args ->
      val limit = args.optInt("limit", 40)
      JSONObject().put("jobs", JSONArray(stateRepository.jobs.value.take(limit).map { j ->
        JSONObject()
          .put("id", j.id)
          .put("type", j.type)
          .put("title", j.title)
          .put("status", j.status)
          .put("progress", j.progress)
          .put("source", j.source)
      }))
    },
    McpToolDefinition(
      name = "app.get_logs",
      category = "app",
      description = "Get recent synchronized lab logs, audit events, and MCP request logs.",
      inputSchema = jsonSchema(mapOf("limit" to prop("integer", "Max log entries"))),
    ) { args ->
      val limit = args.optInt("limit", 40)
      JSONObject().apply {
        put("events", JSONArray(stateRepository.liveEvents.value.take(limit).map { ev ->
          JSONObject().put("seq", ev.sequence).put("type", ev.type.name).put("source", ev.source.wireName).put("summary", ev.summary).put("timestamp_ms", ev.timestampMs)
        }))
        put("mcp_requests", JSONArray(stateRepository.mcpRequestLogs.value.take(limit).map { l ->
          JSONObject().put("method", l.method).put("tool", l.toolOrResourceName ?: "").put("status", l.status).put("duration_ms", l.durationMs).put("timestamp_ms", l.timestampMs)
        }))
      }
    },
  )

  private suspend fun parseInputSpecs(arr: JSONArray?): List<RuntimeInputSpec> {
    if (arr == null) return emptyList()
    val out = mutableListOf<RuntimeInputSpec>()
    for (i in 0 until arr.length()) {
      val obj = arr.getJSONObject(i)
      val name = obj.optString("name", "input_$i")
      val tensorId = obj.optString("tensor_id").takeIf { it.isNotBlank() }
      if (tensorId != null) {
        val t = tensorService.getTensor(tensorId) ?: throw IllegalArgumentException("Tensor not found: $tensorId")
        val decoded = NpyCodec.decode(File(t.dataFilePath).readBytes())
        out.add(RuntimeInputSpec(name, decoded.dtype, decoded.shape, rawLittleEndianBytes = decoded.rawLittleEndianBytes))
      } else if (obj.has("values") && obj.has("shape")) {
        val shapeArr = obj.getJSONArray("shape")
        val shape = List(shapeArr.length()) { shapeArr.getLong(it) }
        val dtype = TensorDtype.fromWire(obj.optString("dtype", "float32"))
        val valsArr = obj.getJSONArray("values")
        val doubles = DoubleArray(valsArr.length()) { valsArr.getDouble(it) }
        val bytes = NpyCodec.doublesToTypedBytes(doubles, dtype)
        out.add(RuntimeInputSpec(name, dtype, shape, rawLittleEndianBytes = bytes))
      } else if (obj.optBoolean("is_none", false)) {
        out.add(RuntimeInputSpec(name, TensorDtype.FLOAT32, emptyList(), isNone = true))
      } else {
        throw IllegalArgumentException("Input '$name' must specify tensor_id or shape+values")
      }
    }
    return out
  }

  private fun modelJson(m: com.example.execlab.core.database.ModelEntity) = JSONObject().apply {
    put("id", m.id)
    put("project_id", m.projectId)
    put("name", m.name)
    put("format", m.format)
    put("size_bytes", m.fileSizeBytes)
    put("sha256", m.sha256)
    put("selected_backend", m.selectedBackend)
    put("load_status", m.loadStatus)
    put("validation_status", m.validationStatus)
    put("methods", JSONArray(m.methodsJson))
    put("revision", m.revision)
  }

  private fun tensorJson(t: com.example.execlab.core.database.TensorEntity) = JSONObject().apply {
    put("id", t.id)
    put("name", t.name)
    put("shape", JSONArray(t.shapeJson))
    put("dtype", t.dtype)
    put("element_count", t.elementCount)
    put("min", t.minVal)
    put("max", t.maxVal)
    put("mean", t.meanVal)
    put("std", t.stdVal)
  }

  private fun inferenceResultJson(r: com.example.execlab.model.inference.InferenceRunResult) = JSONObject().apply {
    put("run_id", r.runId)
    put("model_id", r.modelId)
    put("model_name", r.modelName)
    put("method", r.methodName)
    put("requested_backend", r.requestedBackend.wireName)
    put("actual_backend", r.actualBackend)
    put("cpu_fallback", r.cpuFallback)
    put("latency_ms", r.latencyMs)
    put("outputs", JSONArray(r.outputs.map { o ->
      JSONObject().apply {
        put("index", o.index)
        put("kind", o.kind)
        o.tensorEntity?.let { t ->
          put("tensor_id", t.id)
          put("shape", JSONArray(t.shapeJson))
          put("dtype", t.dtype)
          put("min", t.minVal)
          put("max", t.maxVal)
          put("mean", t.meanVal)
        }
        o.scalarValue?.let { put("value", it) }
      }
    }))
  }
}
