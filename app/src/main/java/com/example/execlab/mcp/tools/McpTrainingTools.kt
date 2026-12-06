package com.example.execlab.mcp.tools

import com.example.execlab.core.common.EventSource
import com.example.execlab.core.database.TrainingCheckpointEntity
import com.example.execlab.core.database.TrainingJobEntity
import com.example.execlab.core.database.TrainingModelEntity
import com.example.execlab.data.repositories.AppStateRepository
import com.example.execlab.mcp.registry.McpToolDefinition
import com.example.execlab.mcp.registry.jsonSchema
import com.example.execlab.mcp.registry.prop
import com.example.execlab.training.ExportInputSpec
import com.example.execlab.training.ModelExportService
import com.example.execlab.training.SplitConfig
import com.example.execlab.training.TrainingHyperparams
import com.example.execlab.training.TrainingJsonCodec
import com.example.execlab.training.TrainingLayerSpec
import com.example.execlab.training.TrainingService
import org.json.JSONArray
import org.json.JSONObject

class McpTrainingTools(
  private val trainingService: TrainingService,
  private val modelExportService: ModelExportService,
  private val stateRepository: AppStateRepository,
) {
  private fun resolveProjectId(args: JSONObject): String =
    args.optString("project_id").takeIf { it.isNotBlank() }
      ?: stateRepository.activeProjectId.value
      ?: throw IllegalArgumentException("No active project")

  fun buildTools(): List<McpToolDefinition> = listOf(
    McpToolDefinition(
      name = "training.list_models",
      category = "training",
      description = "List all created training model projects and architectures.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      JSONObject().put("training_models", JSONArray(trainingService.listModels().map { trainingModelJson(it) }))
    },
    McpToolDefinition(
      name = "training.create_model",
      category = "training",
      description = "Create a trainable model architecture (MLP, Conv1D sequence, Residual MLP, Text classifier, linear/logistic, or custom Python).",
      inputSchema = jsonSchema(
        mapOf(
          "project_id" to prop("string", "Project ID"),
          "name" to prop("string", "Model project name"),
          "framework" to prop("string", "burn_native|native_kotlin_mlp|python_numpy_nn|python_custom_script"),
          "architecture_type" to prop("string", "mlp_classifier|conv1d_sequence|residual_mlp|text_classifier|mlp_regressor|linear_logistic|custom_python"),
          "input_dim" to prop("integer", "Input feature dimension"),
          "output_dim" to prop("integer", "Output dimension / classes"),
          "hidden_units" to prop("array", "Hidden layer widths e.g. [16, 8]"),
          "hidden_activation" to prop("string", "relu|gelu|tanh|sigmoid|linear"),
          "layer_type" to prop("string", "linear|conv1d|layernorm|residual"),
          "loss_function" to prop("string", "cross_entropy|mse|bce"),
          "optimizer" to prop("string", "adam|sgd"),
          "notes" to prop("string", "Notes"),
        ),
        required = listOf("name"),
      ),
    ) { args ->
      val arch = args.optString("architecture_type", "mlp_classifier")
      val inDim = args.optInt("input_dim", 4)
      val outDim = args.optInt("output_dim", if (arch == "mlp_regressor") 1 else 3)
      val hiddenArr = args.optJSONArray("hidden_units")
      val hidden = if (hiddenArr != null) List(hiddenArr.length()) { hiddenArr.getInt(it) } else listOf(16, 8)
      val layerType = args.optString("layer_type").takeIf { it.isNotBlank() } ?: when (arch) {
        "conv1d_sequence" -> "conv1d"
        "residual_mlp" -> "residual"
        else -> "linear"
      }
      val layers = TrainingJsonCodec.buildDefaultLayers(
        architectureType = arch,
        inputDim = inDim,
        outputDim = outDim,
        hiddenUnits = hidden,
        hiddenActivation = args.optString("hidden_activation", "relu"),
        layerType = layerType,
      )
      val m = trainingService.createTrainingModel(
        projectId = resolveProjectId(args),
        name = args.getString("name"),
        framework = args.optString("framework", "burn_native"),
        architectureType = arch,
        inputDim = inDim,
        outputDim = outDim,
        layers = layers,
        lossFunction = args.optString("loss_function", if (arch == "mlp_regressor") "mse" else "cross_entropy"),
        optimizerType = args.optString("optimizer", "adam"),
        notes = args.optString("notes", ""),
        source = EventSource.MCP,
      )
      trainingModelJson(m)
    },
    McpToolDefinition(
      name = "training.configure",
      category = "training",
      description = "Configure a training pipeline linking model, dataset, features, label, split, and hyperparameters.",
      inputSchema = jsonSchema(
        mapOf(
          "project_id" to prop("string", "Project ID"),
          "training_model_id" to prop("string", "Training model ID or name"),
          "dataset_id" to prop("string", "Dataset ID"),
          "feature_columns" to prop("array", "List of feature column names"),
          "label_column" to prop("string", "Target label column name"),
          "engine_path" to prop("string", "burn_native|native_kotlin|python_numpy"),
          "train_ratio" to prop("number", "Train split ratio"),
          "val_ratio" to prop("number", "Val split ratio"),
          "test_ratio" to prop("number", "Test split ratio"),
          "epochs" to prop("integer", "Epoch count"),
          "batch_size" to prop("integer", "Batch size"),
          "learning_rate" to prop("number", "Learning rate"),
          "optimizer" to prop("string", "adam|sgd"),
          "loss_function" to prop("string", "cross_entropy|mse|bce"),
          "seed" to prop("integer", "Random seed"),
          "shuffle" to prop("boolean", "Shuffle batches"),
        ),
        required = listOf("training_model_id", "dataset_id", "feature_columns", "label_column"),
      ),
    ) { args ->
      val fArr = args.getJSONArray("feature_columns")
      val features = List(fArr.length()) { fArr.getString(it) }
      val split = SplitConfig(
        trainRatio = args.optDouble("train_ratio", 0.7),
        valRatio = args.optDouble("val_ratio", 0.15),
        testRatio = args.optDouble("test_ratio", 0.15),
      )
      val model = trainingService.getModel(args.getString("training_model_id"))
        ?: throw IllegalArgumentException("Training model not found")
      val hyper = TrainingHyperparams(
        batchSize = args.optInt("batch_size", 16),
        epochs = args.optInt("epochs", 25),
        learningRate = args.optDouble("learning_rate", 0.01),
        optimizer = args.optString("optimizer", model.optimizerType),
        lossFunction = args.optString("loss_function", model.lossFunction),
        seed = args.optLong("seed", 42L),
        shuffle = args.optBoolean("shuffle", true),
        validationFrequency = args.optInt("validation_frequency", 1),
        checkpointFrequency = args.optInt("checkpoint_frequency", 5),
        earlyStoppingPatience = args.optInt("early_stopping_patience", 0),
      )
      val job = trainingService.configureTrainingJob(
        projectId = resolveProjectId(args),
        trainingModelId = model.id,
        datasetId = args.getString("dataset_id"),
        featureColumns = features,
        labelColumn = args.getString("label_column"),
        splitConfig = split,
        hyperparams = hyper,
        enginePath = args.optString("engine_path", "burn_native"),
        source = EventSource.MCP,
      )
      trainingJobJson(job)
    },
    McpToolDefinition(
      name = "training.start",
      category = "training",
      description = "Start training (either from a configured job_id or by supplying model/dataset/hyperparams).",
      inputSchema = jsonSchema(
        mapOf(
          "job_id" to prop("string", "Optional pre-configured training job ID"),
          "project_id" to prop("string", "Project ID"),
          "training_model_id" to prop("string", "Training model ID or name"),
          "dataset_id" to prop("string", "Dataset ID"),
          "feature_columns" to prop("array", "Feature column names"),
          "label_column" to prop("string", "Target label column name"),
          "engine_path" to prop("string", "burn_native|native_kotlin|python_numpy"),
          "epochs" to prop("integer", "Epoch count"),
          "batch_size" to prop("integer", "Batch size"),
          "learning_rate" to prop("number", "Learning rate"),
          "resume_checkpoint_id" to prop("string", "Optional checkpoint ID to resume from"),
          "wait" to prop("boolean", "Wait for training completion before returning"),
        ),
      ),
    ) { args ->
      val existingJobId = args.optString("job_id").takeIf { it.isNotBlank() }
      val wait = args.optBoolean("wait", false)
      val job = if (existingJobId != null) {
        val existing = trainingService.getJob(existingJobId)
          ?: throw IllegalArgumentException("Training job not found: $existingJobId")
        val fArr = JSONArray(existing.featureColumnsJson)
        val features = List(fArr.length()) { fArr.getString(it) }
        trainingService.startTraining(
          projectId = existing.projectId,
          trainingModelId = existing.trainingModelId,
          datasetId = existing.datasetId,
          featureColumns = features,
          labelColumn = existing.labelColumn,
          splitConfig = TrainingJsonCodec.parseSplit(existing.splitConfigJson),
          hyperparams = TrainingJsonCodec.parseHyperparams(existing.hyperparamsJson),
          enginePath = existing.enginePath,
          resumeFromCheckpointId = args.optString("resume_checkpoint_id").takeIf { it.isNotBlank() },
          existingJobId = existing.id,
          waitForCompletion = wait,
          source = EventSource.MCP,
        )
      } else {
        val modelId = args.getString("training_model_id")
        val model = trainingService.getModel(modelId) ?: throw IllegalArgumentException("Training model not found: $modelId")
        val fArr = args.getJSONArray("feature_columns")
        val features = List(fArr.length()) { fArr.getString(it) }
        val hyper = TrainingHyperparams(
          batchSize = args.optInt("batch_size", 16),
          epochs = args.optInt("epochs", 25),
          learningRate = args.optDouble("learning_rate", 0.01),
          optimizer = args.optString("optimizer", model.optimizerType),
          lossFunction = args.optString("loss_function", model.lossFunction),
          seed = args.optLong("seed", 42L),
          shuffle = args.optBoolean("shuffle", true),
          validationFrequency = args.optInt("validation_frequency", 1),
          checkpointFrequency = args.optInt("checkpoint_frequency", 5),
          earlyStoppingPatience = args.optInt("early_stopping_patience", 0),
        )
        trainingService.startTraining(
          projectId = resolveProjectId(args),
          trainingModelId = model.id,
          datasetId = args.getString("dataset_id"),
          featureColumns = features,
          labelColumn = args.getString("label_column"),
          splitConfig = SplitConfig(),
          hyperparams = hyper,
          enginePath = args.optString("engine_path", "burn_native"),
          resumeFromCheckpointId = args.optString("resume_checkpoint_id").takeIf { it.isNotBlank() },
          waitForCompletion = wait,
          source = EventSource.MCP,
        )
      }
      trainingJobJson(job)
    },
    McpToolDefinition(
      name = "training.get_status",
      category = "training",
      description = "Get live status and progress of a training job.",
      inputSchema = jsonSchema(mapOf("job_id" to prop("string", "Training job ID")), required = listOf("job_id")),
    ) { args ->
      val j = trainingService.getJob(args.getString("job_id")) ?: throw IllegalArgumentException("Training job not found")
      trainingJobJson(j)
    },
    McpToolDefinition(
      name = "training.get_metrics",
      category = "training",
      description = "Get epoch-by-epoch loss and accuracy curves for a training job.",
      inputSchema = jsonSchema(mapOf("job_id" to prop("string", "Training job ID")), required = listOf("job_id")),
    ) { args ->
      val j = trainingService.getJob(args.getString("job_id")) ?: throw IllegalArgumentException("Training job not found")
      JSONObject().apply {
        put("job_id", j.id)
        put("status", j.status)
        put("current_epoch", j.currentEpoch)
        put("total_epochs", j.totalEpochs)
        put("train_loss", j.trainLoss)
        put("val_loss", j.valLoss)
        put("train_accuracy", j.trainAccuracy)
        put("val_accuracy", j.valAccuracy)
        put("best_val_loss", j.bestValLoss)
        put("history", runCatching { JSONArray(j.metricsHistoryJson) }.getOrElse { JSONArray() })
      }
    },
    McpToolDefinition(
      name = "training.get_logs",
      category = "training",
      description = "Get execution logs and any error traceback for a training job.",
      inputSchema = jsonSchema(mapOf("job_id" to prop("string", "Training job ID")), required = listOf("job_id")),
    ) { args ->
      val j = trainingService.getJob(args.getString("job_id")) ?: throw IllegalArgumentException("Training job not found")
      JSONObject().apply {
        put("job_id", j.id)
        put("status", j.status)
        put("logs", j.logsText)
        put("error_traceback", j.errorTraceback)
      }
    },
    McpToolDefinition(
      name = "training.stop",
      category = "training",
      description = "Stop/cancel an active training job.",
      inputSchema = jsonSchema(mapOf("job_id" to prop("string", "Training job ID")), required = listOf("job_id")),
    ) { args ->
      JSONObject().put("stopped", trainingService.stopTraining(args.getString("job_id"), EventSource.MCP))
    },
    McpToolDefinition(
      name = "training.list_jobs",
      category = "training",
      description = "List all recent and active training jobs.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      JSONObject().put("training_jobs", JSONArray(trainingService.listJobs().map { trainingJobJson(it) }))
    },
    McpToolDefinition(
      name = "training.save_checkpoint",
      category = "training",
      description = "Save a checkpoint for a training model.",
      inputSchema = jsonSchema(mapOf("training_model_id" to prop("string", "Training model ID"), "job_id" to prop("string", "Optional training job ID")), required = listOf("training_model_id")),
    ) { args ->
      val ckpt = trainingService.saveManualCheckpoint(
        trainingModelId = args.getString("training_model_id"),
        jobId = args.optString("job_id", ""),
        source = EventSource.MCP,
      )
      checkpointJson(ckpt)
    },
    McpToolDefinition(
      name = "training.list_checkpoints",
      category = "training",
      description = "List saved training checkpoints (optionally filtered by model_id).",
      inputSchema = jsonSchema(mapOf("training_model_id" to prop("string", "Optional training model ID"))),
    ) { args ->
      val mid = args.optString("training_model_id").takeIf { it.isNotBlank() }
      JSONObject().put("checkpoints", JSONArray(trainingService.listCheckpoints(mid).map { checkpointJson(it) }))
    },
    McpToolDefinition(
      name = "training.load_checkpoint",
      category = "training",
      description = "Load a saved checkpoint into active training memory.",
      inputSchema = jsonSchema(mapOf("checkpoint_id" to prop("string", "Checkpoint ID")), required = listOf("checkpoint_id")),
    ) { args ->
      val ckpt = trainingService.loadCheckpoint(args.getString("checkpoint_id"), EventSource.MCP)
      JSONObject().apply {
        put("loaded", true)
        put("epoch", ckpt.epoch)
        put("architecture_type", ckpt.architectureType)
        put("input_dim", ckpt.inputDim)
        put("output_dim", ckpt.outputDim)
        put("layers_count", ckpt.layers.size)
      }
    },
    McpToolDefinition(
      name = "training.evaluate",
      category = "training",
      description = "Evaluate a trained checkpoint on train, val, or test dataset split.",
      inputSchema = jsonSchema(
        mapOf(
          "training_model_id" to prop("string", "Training model ID"),
          "checkpoint_id" to prop("string", "Optional checkpoint ID"),
          "dataset_id" to prop("string", "Optional dataset ID"),
          "split" to prop("string", "test|val|train"),
        ),
        required = listOf("training_model_id"),
      ),
    ) { args ->
      val res = trainingService.evaluateModel(
        trainingModelId = args.getString("training_model_id"),
        checkpointId = args.optString("checkpoint_id").takeIf { it.isNotBlank() },
        datasetId = args.optString("dataset_id").takeIf { it.isNotBlank() },
        splitName = args.optString("split", "test"),
        source = EventSource.MCP,
      )
      JSONObject().apply {
        put("training_model_id", res.trainingModelId)
        put("checkpoint_id", res.checkpointId)
        put("dataset_id", res.datasetId)
        put("split", res.splitName)
        put("sample_count", res.sampleCount)
        put("loss", res.loss)
        put("accuracy", res.accuracy)
        put("mae", res.mae)
        put("rmse", res.rmse)
      }
    },
    McpToolDefinition(
      name = "training.export_model",
      category = "training",
      description = "Export a trained model directly to weights JSON (.weights.json) or portable weight bundle (.zip) and register in Model Library.",
      inputSchema = jsonSchema(
        mapOf(
          "training_model_id" to prop("string", "Training model ID"),
          "checkpoint_id" to prop("string", "Optional checkpoint ID"),
          "input_name" to prop("string", "Input tensor name"),
          "dtype" to prop("string", "Input dtype (default float32)"),
          "shape" to prop("array", "Export input shape e.g. [1, 4]"),
          "target_backend" to prop("string", "auto|vulkan|xnnpack|cpu_ref"),
          "export_format" to prop("string", "weights_json|bundle"),
          "register" to prop("boolean", "Register in Model Library (default true)"),
        ),
        required = listOf("training_model_id"),
      ),
    ) { args ->
      val shapeArr = args.optJSONArray("shape")
      val shape = if (shapeArr != null) List(shapeArr.length()) { shapeArr.getLong(it) } else emptyList()
      val res = modelExportService.exportTrainedModel(
        trainingModelId = args.getString("training_model_id"),
        checkpointId = args.optString("checkpoint_id").takeIf { it.isNotBlank() },
        inputSpec = ExportInputSpec(
          inputName = args.optString("input_name", "features"),
          dtype = args.optString("dtype", "float32"),
          shape = shape,
          targetBackend = args.optString("target_backend", "auto"),
          exportFormat = args.optString("export_format", "weights_json"),
        ),
        registerInLibrary = args.optBoolean("register", true),
        source = EventSource.MCP,
      )
      JSONObject().apply {
        put("training_model_id", res.trainingModelId)
        put("checkpoint_id", res.checkpointId)
        put("registered_model_id", res.registeredModelId)
        put("registered_model_name", res.registeredModelName)
        put("artifact_format", res.artifactFormat)
        put("artifact_path", res.artifactPath)
        put("host_aot_script_path", res.hostAotScriptPath)
        put("validation_status", res.validationStatus)
        put("stages", JSONArray(res.stages.map {
          JSONObject().put("stage", it.stageNumber).put("title", it.title).put("status", it.status).put("detail", it.detail)
        }))
      }
    },
  )

  private fun trainingModelJson(m: TrainingModelEntity): JSONObject = JSONObject().apply {
    put("id", m.id)
    put("project_id", m.projectId)
    put("name", m.name)
    put("framework", m.framework)
    put("architecture_type", m.architectureType)
    put("input_dim", m.inputDim)
    put("output_dim", m.outputDim)
    put("layers", runCatching { JSONArray(m.layersJson) }.getOrElse { JSONArray() })
    put("loss_function", m.lossFunction)
    put("optimizer", m.optimizerType)
    put("parameter_count", m.parameterCount)
    put("status", m.status)
    put("latest_checkpoint_id", m.latestCheckpointId ?: JSONObject.NULL)
    put("exported_model_id", m.exportedPteModelId ?: JSONObject.NULL)
    put("revision", m.revision)
  }

  private fun trainingJobJson(j: TrainingJobEntity): JSONObject = JSONObject().apply {
    put("id", j.id)
    put("project_id", j.projectId)
    put("training_model_id", j.trainingModelId)
    put("dataset_id", j.datasetId)
    put("engine_path", j.enginePath)
    put("status", j.status)
    put("current_epoch", j.currentEpoch)
    put("total_epochs", j.totalEpochs)
    put("current_lr", j.currentLr)
    put("train_loss", j.trainLoss)
    put("val_loss", j.valLoss)
    put("train_accuracy", j.trainAccuracy)
    put("val_accuracy", j.valAccuracy)
    put("best_val_loss", if (j.bestValLoss > 1e100) JSONObject.NULL else j.bestValLoss)
    put("duration_ms", j.durationMs)
  }

  private fun checkpointJson(c: TrainingCheckpointEntity): JSONObject = JSONObject().apply {
    put("id", c.id)
    put("training_model_id", c.trainingModelId)
    put("training_job_id", c.trainingJobId)
    put("epoch", c.epoch)
    put("format", c.format)
    put("weights_file_path", c.weightsFilePath)
    put("train_loss", c.trainLoss)
    put("val_loss", c.valLoss)
    put("val_accuracy", c.valAccuracy)
    put("is_best", c.isBest)
    put("created_at_ms", c.createdAtMs)
  }
}
