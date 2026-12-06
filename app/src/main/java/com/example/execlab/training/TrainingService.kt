package com.example.execlab.training

import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import com.example.execlab.core.common.JobStatus
import com.example.execlab.core.common.JobType
import com.example.execlab.core.database.TrainingCheckpointDao
import com.example.execlab.core.database.TrainingCheckpointEntity
import com.example.execlab.core.database.TrainingJobDao
import com.example.execlab.core.database.TrainingJobEntity
import com.example.execlab.core.database.TrainingModelDao
import com.example.execlab.core.database.TrainingModelEntity
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.filesystem.FilesystemService
import com.example.execlab.core.jobmanager.JobService
import com.example.execlab.feature.datasets.DatasetService
import com.example.execlab.runtime.BurnNativeBridge
import com.example.execlab.runtime.RuntimePreferences
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.min
import kotlin.random.Random

class TrainingService(
  private val trainingModelDao: TrainingModelDao,
  private val trainingJobDao: TrainingJobDao,
  private val checkpointDao: TrainingCheckpointDao,
  private val datasetService: DatasetService,
  private val filesystemService: FilesystemService,
  private val jobService: JobService,
  private val eventBus: ApplicationEventBus,
  private val runtimePreferences: RuntimePreferences? = null,
) {
  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private val stopFlags = ConcurrentHashMap<String, AtomicBoolean>()
  private val pauseFlags = ConcurrentHashMap<String, AtomicBoolean>()

  // Live in-memory snapshot of active checkpoint weights keyed by trainingModelId for immediate checkpoint save/load
  private val activeWeightsCache = ConcurrentHashMap<String, SerializedModelCheckpoint>()

  @Volatile
  private var pythonExecutor: (suspend (projectId: String, code: String, argsJson: String) -> Pair<Int, String>)? = null

  fun setPythonExecutor(
    executor: suspend (projectId: String, code: String, argsJson: String) -> Pair<Int, String>,
  ) {
    pythonExecutor = executor
  }

  private val checkpointsRoot: File
    get() = File(filesystemService.projectsRoot.parentFile, "training_checkpoints").apply { mkdirs() }

  suspend fun listModels(): List<TrainingModelEntity> = trainingModelDao.getAll()

  suspend fun getModel(idOrName: String): TrainingModelEntity? =
    trainingModelDao.getById(idOrName) ?: trainingModelDao.getByName(idOrName)

  suspend fun listJobs(): List<TrainingJobEntity> = trainingJobDao.getAll()

  suspend fun getJob(jobId: String): TrainingJobEntity? = trainingJobDao.getById(jobId)

  suspend fun listCheckpoints(modelId: String? = null): List<TrainingCheckpointEntity> =
    if (modelId.isNullOrBlank()) checkpointDao.observeAll().let { trainingCheckpointAll() }
    else checkpointDao.getForModel(modelId)

  private suspend fun trainingCheckpointAll(): List<TrainingCheckpointEntity> {
    val models = trainingModelDao.getAll()
    val all = mutableListOf<TrainingCheckpointEntity>()
    models.forEach { m -> all.addAll(checkpointDao.getForModel(m.id)) }
    return all.sortedByDescending { it.createdAtMs }
  }

  suspend fun getCheckpoint(id: String): TrainingCheckpointEntity? = checkpointDao.getById(id)

  suspend fun createTrainingModel(
    projectId: String,
    name: String,
    framework: String = "native_kotlin_mlp", // native_kotlin_mlp | python_numpy_nn | python_custom_script
    architectureType: String = "mlp_classifier", // mlp_classifier | mlp_regressor | linear_logistic | custom_python
    inputDim: Int = 4,
    outputDim: Int = 3,
    layers: List<TrainingLayerSpec>? = null,
    lossFunction: String = if (architectureType == "mlp_regressor") "mse" else "cross_entropy",
    optimizerType: String = "adam",
    pythonCode: String? = null,
    notes: String = "",
    source: EventSource = EventSource.UI,
  ): TrainingModelEntity = withContext(Dispatchers.IO) {
    require(name.isNotBlank()) { "Model name cannot be blank" }
    require(inputDim in 1..4096 && outputDim in 1..4096) { "Input/output dimensions must be 1..4096" }
    val resolvedLayers = layers?.takeIf { it.isNotEmpty() } ?: TrainingJsonCodec.buildDefaultLayers(
      architectureType = architectureType,
      inputDim = inputDim,
      outputDim = outputDim,
      hiddenUnits = listOf(16, 8),
      hiddenActivation = "relu",
    )
    val paramCount = TrainingJsonCodec.countParameters(resolvedLayers)
    val now = System.currentTimeMillis()
    val id = IdGenerator.newId("tmdl")
    val resolvedCode = pythonCode?.takeIf { it.isNotBlank() }
      ?: TrainingJsonCodec.defaultPythonTrainingScript(name.trim(), inputDim, outputDim)

    val entity = TrainingModelEntity(
      id = id,
      projectId = projectId,
      name = name.trim(),
      framework = framework,
      architectureType = architectureType,
      inputDim = resolvedLayers.first().inFeatures,
      outputDim = resolvedLayers.last().outFeatures,
      layersJson = TrainingJsonCodec.encodeLayers(resolvedLayers),
      lossFunction = lossFunction,
      optimizerType = optimizerType,
      pythonDefinitionCode = resolvedCode,
      parameterCount = paramCount,
      status = "DRAFT",
      latestCheckpointId = null,
      exportedPteModelId = null,
      notes = notes,
      createdAtMs = now,
      updatedAtMs = now,
      revision = 1L,
    )
    trainingModelDao.upsert(entity)

    // Persist editable architecture JSON in project workspace
    val safeName = entity.name.replace(Regex("[^A-Za-z0-9_.-]"), "_")
    runCatching {
      filesystemService.writeFile(
        projectId = projectId,
        relativePath = "training/${safeName}_arch.json",
        content = JSONObject().apply {
          put("id", entity.id)
          put("name", entity.name)
          put("framework", entity.framework)
          put("architecture_type", entity.architectureType)
          put("input_dim", entity.inputDim)
          put("output_dim", entity.outputDim)
          put("loss_function", entity.lossFunction)
          put("optimizer_type", entity.optimizerType)
          put("parameter_count", entity.parameterCount)
          put("layers", JSONArray(entity.layersJson))
        }.toString(2),
        source = source,
      )
      if (framework.startsWith("python")) {
        filesystemService.writeFile(
          projectId = projectId,
          relativePath = "training/${safeName}_train.py",
          content = resolvedCode,
          source = source,
        )
      }
    }

    eventBus.emit(
      type = EventType.TRAINING_MODEL_CREATED,
      source = source,
      summary = "Created training model '${entity.name}' (${entity.architectureType}, $paramCount params)",
      projectId = projectId,
      resourceId = entity.id,
      revision = entity.revision,
    )
    entity
  }

  suspend fun updateTrainingModel(
    modelId: String,
    layers: List<TrainingLayerSpec>? = null,
    lossFunction: String? = null,
    optimizerType: String? = null,
    pythonDefinitionCode: String? = null,
    notes: String? = null,
    source: EventSource = EventSource.UI,
  ): TrainingModelEntity = withContext(Dispatchers.IO) {
    val current = getModel(modelId) ?: throw IllegalArgumentException("Training model not found: $modelId")
    val newLayers = layers?.takeIf { it.isNotEmpty() } ?: TrainingJsonCodec.parseLayers(current.layersJson)
    val updated = current.copy(
      inputDim = newLayers.firstOrNull()?.inFeatures ?: current.inputDim,
      outputDim = newLayers.lastOrNull()?.outFeatures ?: current.outputDim,
      layersJson = TrainingJsonCodec.encodeLayers(newLayers),
      lossFunction = lossFunction ?: current.lossFunction,
      optimizerType = optimizerType ?: current.optimizerType,
      pythonDefinitionCode = pythonDefinitionCode ?: current.pythonDefinitionCode,
      parameterCount = TrainingJsonCodec.countParameters(newLayers),
      notes = notes ?: current.notes,
      updatedAtMs = System.currentTimeMillis(),
      revision = current.revision + 1L,
    )
    trainingModelDao.upsert(updated)
    eventBus.emit(
      type = EventType.CONFIGURATION_UPDATED,
      source = source,
      summary = "Updated architecture for '${updated.name}' (${updated.parameterCount} params)",
      projectId = updated.projectId,
      resourceId = updated.id,
      revision = updated.revision,
    )
    updated
  }

  suspend fun configureTrainingJob(
    projectId: String,
    trainingModelId: String,
    datasetId: String,
    featureColumns: List<String>,
    labelColumn: String,
    splitConfig: SplitConfig = SplitConfig(),
    hyperparams: TrainingHyperparams = TrainingHyperparams(),
    enginePath: String = "native_kotlin", // native_kotlin | python_numpy
    source: EventSource = EventSource.UI,
  ): TrainingJobEntity = withContext(Dispatchers.IO) {
    val model = getModel(trainingModelId) ?: throw IllegalArgumentException("Training model not found: $trainingModelId")
    val ds = datasetService.getDataset(datasetId) ?: throw IllegalArgumentException("Dataset not found: $datasetId")
    require(featureColumns.isNotEmpty()) { "Select at least one feature column" }
    require(labelColumn.isNotBlank()) { "Select a target label column" }

    val now = System.currentTimeMillis()
    val jobId = IdGenerator.newId("tjob")
    val dsInfo = JSONObject().apply {
      put("dataset_id", ds.id)
      put("dataset_name", ds.name)
      put("rows", ds.rowCount)
      put("columns", ds.columnCount)
      put("features", JSONArray(featureColumns))
      put("label", labelColumn)
    }.toString()

    val entity = TrainingJobEntity(
      id = jobId,
      projectId = projectId,
      trainingModelId = model.id,
      datasetId = ds.id,
      enginePath = enginePath,
      status = JobStatus.QUEUED.name,
      featureColumnsJson = JSONArray(featureColumns).toString(),
      labelColumn = labelColumn,
      splitConfigJson = TrainingJsonCodec.encodeSplit(splitConfig),
      hyperparamsJson = TrainingJsonCodec.encodeHyperparams(hyperparams),
      currentEpoch = 0,
      totalEpochs = hyperparams.epochs,
      currentBatch = 0,
      totalBatches = 0,
      currentLr = hyperparams.learningRate,
      trainLoss = 0.0,
      valLoss = 0.0,
      trainAccuracy = 0.0,
      valAccuracy = 0.0,
      bestValLoss = Double.MAX_VALUE,
      metricsHistoryJson = "[]",
      logsText = "[Configured] Model='${model.name}', Dataset='${ds.name}', Engine='$enginePath'\n",
      errorTraceback = "",
      durationMs = 0L,
      datasetInfoJson = dsInfo,
      startedAtMs = now,
      updatedAtMs = now,
      endedAtMs = null,
    )
    trainingJobDao.upsert(entity)
    eventBus.emit(
      type = EventType.CONFIGURATION_UPDATED,
      source = source,
      summary = "Configured training job for '${model.name}' on '${ds.name}'",
      projectId = projectId,
      resourceId = jobId,
    )
    entity
  }

  /**
   * Starts executable training on either Path A (Native Kotlin MLP/Linear Engine)
   * or Path B (Python NumPy Training Engine via Chaquopy).
   * Supports resuming from an existing checkpoint or an interrupted/paused job.
   */
  suspend fun startTraining(
    projectId: String,
    trainingModelId: String,
    datasetId: String,
    featureColumns: List<String>,
    labelColumn: String,
    splitConfig: SplitConfig = SplitConfig(),
    hyperparams: TrainingHyperparams = TrainingHyperparams(),
    enginePath: String = "native_kotlin",
    resumeFromCheckpointId: String? = null,
    existingJobId: String? = null,
    waitForCompletion: Boolean = false,
    source: EventSource = EventSource.UI,
  ): TrainingJobEntity {
    val model = getModel(trainingModelId) ?: throw IllegalArgumentException("Training model not found: $trainingModelId")
    val ds = datasetService.getDataset(datasetId) ?: throw IllegalArgumentException("Dataset not found: $datasetId")

    val job = if (existingJobId != null) {
      trainingJobDao.getById(existingJobId)?.copy(
        status = JobStatus.RUNNING.name,
        startedAtMs = System.currentTimeMillis(),
        updatedAtMs = System.currentTimeMillis(),
        endedAtMs = null,
      ) ?: configureTrainingJob(projectId, model.id, ds.id, featureColumns, labelColumn, splitConfig, hyperparams, enginePath, source)
    } else {
      configureTrainingJob(projectId, model.id, ds.id, featureColumns, labelColumn, splitConfig, hyperparams, enginePath, source)
    }

    val stopFlag = AtomicBoolean(false)
    val pauseFlag = AtomicBoolean(false)
    stopFlags[job.id] = stopFlag
    pauseFlags[job.id] = pauseFlag

    val runningJob = job.copy(status = JobStatus.RUNNING.name, updatedAtMs = System.currentTimeMillis())
    trainingJobDao.upsert(runningJob)

    eventBus.emit(
      type = EventType.TRAINING_STARTED,
      source = source,
      summary = "Started ${enginePath} training for '${model.name}' (${hyperparams.epochs} epochs)",
      projectId = projectId,
      resourceId = job.id,
      payload = mapOf("model_id" to model.id, "dataset_id" to ds.id, "engine" to enginePath),
    )

    val parentJob = jobService.submitJob(
      type = JobType.TRAINING,
      title = "Train '${model.name}' ($enginePath)",
      projectId = projectId,
      source = source,
      onCancelHook = {
        stopFlag.set(true)
        pauseFlag.set(false)
      },
    ) { ctx ->
      if (enginePath == "python_numpy") {
        executePythonTraining(
          jobId = job.id,
          model = model,
          datasetId = ds.id,
          featureColumns = featureColumns,
          labelColumn = labelColumn,
          splitConfig = splitConfig,
          hyperparams = hyperparams,
          source = source,
          ctxReport = { p, msg -> ctx.reportProgress(p, msg) },
        )
      } else {
        executeNativeTraining(
          jobId = job.id,
          model = model,
          datasetId = ds.id,
          featureColumns = featureColumns,
          labelColumn = labelColumn,
          splitConfig = splitConfig,
          hyperparams = hyperparams,
          resumeFromCheckpointId = resumeFromCheckpointId,
          stopFlag = stopFlag,
          pauseFlag = pauseFlag,
          source = source,
          ctxReport = { p, msg -> ctx.reportProgress(p, msg) },
        )
      }
    }

    if (waitForCompletion) {
      // Wait cleanly until TrainingJobEntity leaves RUNNING/QUEUED state
      var latest = trainingJobDao.getById(job.id)
      var ticks = 0
      while (latest != null && (latest.status == JobStatus.RUNNING.name || latest.status == JobStatus.QUEUED.name) && ticks < 600) {
        delay(25)
        latest = trainingJobDao.getById(job.id)
        ticks++
      }
      return latest ?: runningJob
    }

    return trainingJobDao.getById(job.id) ?: runningJob
  }

  private suspend fun executeNativeTraining(
    jobId: String,
    model: TrainingModelEntity,
    datasetId: String,
    featureColumns: List<String>,
    labelColumn: String,
    splitConfig: SplitConfig,
    hyperparams: TrainingHyperparams,
    resumeFromCheckpointId: String?,
    stopFlag: AtomicBoolean,
    pauseFlag: AtomicBoolean,
    source: EventSource,
    ctxReport: suspend (Float, String) -> Unit,
  ): String {
    val t0 = System.currentTimeMillis()
    val logs = StringBuilder()
    fun appendLog(msg: String) {
      logs.appendLine(msg)
    }

    try {
      val preview = datasetService.previewDataset(datasetId, offset = 0, limit = 10000)
      val isClassification = model.architectureType != "mlp_regressor" && hyperparams.lossFunction != "mse"
      val split = NativeTrainingEngine.prepareTabularDataset(
        headers = preview.headers,
        rows = preview.rows,
        featureColumns = featureColumns,
        labelColumn = labelColumn,
        splitConfig = splitConfig,
        isClassification = isClassification,
        seed = hyperparams.seed,
      )

      val expectedOut = if (isClassification) maxOf(2, split.classLabels.size) else 1
      val rawLayers = TrainingJsonCodec.parseLayers(model.layersJson)
      val alignedLayers = if (rawLayers.isNotEmpty() &&
        rawLayers.first().inFeatures == featureColumns.size &&
        rawLayers.last().outFeatures == expectedOut
      ) {
        rawLayers
      } else {
        TrainingJsonCodec.buildDefaultLayers(
          architectureType = model.architectureType,
          inputDim = featureColumns.size,
          outputDim = expectedOut,
          hiddenUnits = rawLayers.dropLast(1).map { it.outFeatures }.ifEmpty { listOf(16, 8) },
          hiddenActivation = rawLayers.firstOrNull()?.activation ?: "relu",
        )
      }

      val totalParams = TrainingJsonCodec.countParameters(alignedLayers)
      if (totalParams > NativeTrainingEngine.MAX_RECOMMENDED_PARAMS_MOBILE) {
        appendLog("[Resource Warning] Parameter count $totalParams exceeds mobile recommendation (${NativeTrainingEngine.MAX_RECOMMENDED_PARAMS_MOBILE}).")
      }

      val preferVulkan = runtimePreferences?.vulkanEnabled?.value ?: true
      if (BurnNativeBridge.isNativeLoaded && resumeFromCheckpointId.isNullOrBlank()) {
        val reqObj = JSONObject().apply {
          put("model_name", model.name)
          put("architecture_type", model.architectureType)
          put("input_dim", featureColumns.size)
          put("output_dim", expectedOut)
          put("loss_function", hyperparams.lossFunction)
          put("optimizer", hyperparams.optimizer)
          put("epochs", hyperparams.epochs)
          put("batch_size", hyperparams.batchSize)
          put("learning_rate", hyperparams.learningRate)
          put("layers", JSONArray(TrainingJsonCodec.encodeLayers(alignedLayers)))
          put("train_x", JSONArray(split.trainX.map { row -> JSONArray(row.toList()) }))
          put("train_y", JSONArray(split.trainY.toList()))
          put("val_x", JSONArray(split.valX.map { row -> JSONArray(row.toList()) }))
          put("val_y", JSONArray(split.valY.toList()))
          put("feature_means", JSONArray(split.featureMeans.toList()))
          put("feature_stds", JSONArray(split.featureStds.toList()))
          put("class_labels", JSONArray(split.classLabels))
        }
        appendLog("[Burn Native] Launching Rust Burn 0.22 training (preferVulkan=$preferVulkan, ${alignedLayers.size} layers)...")
        val burnResp = BurnNativeBridge.trainModelJson(reqObj.toString(), preferVulkan)
        if (burnResp != null && burnResp.optBoolean("ok", false)) {
          val actualBackend = burnResp.optString("actual_backend", "Burn Runtime")
          val metricsArr = burnResp.optJSONArray("metrics_history") ?: JSONArray()
          val hist = List(metricsArr.length()) { idx ->
            val mo = metricsArr.getJSONObject(idx)
            EpochMetricPoint(
              epoch = mo.optInt("epoch", idx + 1),
              trainLoss = mo.optDouble("train_loss", 0.0),
              valLoss = mo.optDouble("val_loss", 0.0),
              trainAccuracy = mo.optDouble("train_acc", 0.0),
              valAccuracy = mo.optDouble("val_acc", 0.0),
              lr = hyperparams.learningRate,
              durationMs = mo.optLong("duration_ms", 1L),
            )
          }
          val ckptObj = burnResp.optJSONObject("checkpoint")
          if (ckptObj != null) {
            val decoded = NativeTrainingEngine.decodeCheckpointJson(ckptObj.toString()).copy(epoch = hyperparams.epochs)
            activeWeightsCache[model.id] = decoded
            val lastPt = hist.lastOrNull()
            val ckpt = persistCheckpointInternal(
              projectId = model.projectId,
              model = model,
              jobId = jobId,
              ckptState = decoded,
              trainLoss = lastPt?.trainLoss ?: 0.0,
              valLoss = lastPt?.valLoss ?: 0.0,
              valAccuracy = lastPt?.valAccuracy ?: 0.0,
              isBest = true,
              source = source,
            )
            appendLog("[Burn Native] Training complete on $actualBackend (${hist.size} epochs)")
            val now = System.currentTimeMillis()
            trainingModelDao.upsert(
              model.copy(
                inputDim = featureColumns.size,
                outputDim = expectedOut,
                layersJson = TrainingJsonCodec.encodeLayers(alignedLayers),
                parameterCount = totalParams,
                status = "TRAINED",
                latestCheckpointId = ckpt.id,
                updatedAtMs = now,
                revision = model.revision + 1L,
              )
            )
            val bestVal = hist.minOfOrNull { it.valLoss } ?: (lastPt?.valLoss ?: 0.0)
            trainingJobDao.upsert(
              trainingJobDao.getById(jobId)!!.copy(
                status = JobStatus.COMPLETED.name,
                currentEpoch = hyperparams.epochs,
                totalEpochs = hyperparams.epochs,
                currentLr = hyperparams.learningRate,
                trainLoss = lastPt?.trainLoss ?: 0.0,
                valLoss = lastPt?.valLoss ?: 0.0,
                trainAccuracy = lastPt?.trainAccuracy ?: 0.0,
                valAccuracy = lastPt?.valAccuracy ?: 0.0,
                bestValLoss = bestVal,
                metricsHistoryJson = TrainingJsonCodec.encodeMetricsHistory(hist),
                logsText = logs.toString(),
                durationMs = now - t0,
                updatedAtMs = now,
                endedAtMs = now,
              )
            )
            ctxReport(1f, "Completed on $actualBackend")
            eventBus.emit(
              type = EventType.TRAINING_COMPLETED,
              source = source,
              summary = "Burn training completed for '${model.name}' on $actualBackend",
              projectId = model.projectId,
              resourceId = jobId,
            )
            return JSONObject().apply {
              put("job_id", jobId)
              put("status", "COMPLETED")
              put("backend", actualBackend)
              put("latest_checkpoint_id", ckpt.id)
            }.toString()
          }
        }
      }

      val weights: List<DenseLayerWeights>
      var startEpoch = 1
      var adamStep = 0
      val history = mutableListOf<EpochMetricPoint>()
      var bestValLoss = Double.MAX_VALUE

      if (!resumeFromCheckpointId.isNullOrBlank()) {
        val ckpt = checkpointDao.getById(resumeFromCheckpointId)
          ?: throw IllegalArgumentException("Checkpoint not found: $resumeFromCheckpointId")
        val decoded = NativeTrainingEngine.decodeCheckpointJson(File(ckpt.weightsFilePath).readText())
        weights = decoded.layers
        startEpoch = decoded.epoch + 1
        adamStep = decoded.adamStep
        appendLog("[Resume] Loaded checkpoint ${ckpt.id} (epoch=${decoded.epoch}, valLoss=${"%.4f".format(ckpt.valLoss)})")
      } else {
        weights = NativeTrainingEngine.initializeWeights(alignedLayers, hyperparams.seed)
        val fallbackNote = if (BurnNativeBridge.isNativeLoaded) "Resuming/step-loop CPU" else "XNNPACK/Kotlin CPU fallback (libburn_lab.so built in CI)"
        appendLog("[Init] Initialized ${weights.size} layers ($totalParams params) on $fallbackNote, train=${split.trainX.size}, val=${split.valX.size}, test=${split.testX.size}")
      }

      val adamState = NativeTrainingEngine.AdamOptimizerState(weights).apply { step = adamStep }
      val rng = Random(hyperparams.seed)
      val nTrain = split.trainX.size
      val batchSize = hyperparams.batchSize.coerceIn(1, nTrain)
      val totalBatches = ((nTrain + batchSize - 1) / batchSize).coerceAtLeast(1)
      var epochsWithoutImprove = 0
      var latestCheckpointId: String? = model.latestCheckpointId

      for (epoch in startEpoch..hyperparams.epochs) {
        if (stopFlag.get()) {
          throw CancellationException("Training stopped by user/MCP")
        }
        while (pauseFlag.get()) {
          val curJob = trainingJobDao.getById(jobId)
          if (curJob != null && curJob.status != "PAUSED") {
            trainingJobDao.upsert(curJob.copy(status = "PAUSED", logsText = logs.toString(), updatedAtMs = System.currentTimeMillis()))
          }
          if (stopFlag.get()) throw CancellationException("Training stopped while paused")
          delay(100)
        }

        val epStart = System.currentTimeMillis()
        val order = (0 until nTrain).toMutableList()
        if (hyperparams.shuffle) order.shuffle(rng)

        var epochLossSum = 0.0
        var epochCorrect = 0
        var batchesRun = 0

        for (b in 0 until totalBatches) {
          if (stopFlag.get()) throw CancellationException("Training stopped by user/MCP")
          val from = b * batchSize
          val to = min(nTrain, from + batchSize)
          val bSize = to - from
          val bx = Array(bSize) { i -> split.trainX[order[from + i]] }
          val by = DoubleArray(bSize) { i -> split.trainY[order[from + i]] }

          val (bLoss, bCorr) = NativeTrainingEngine.trainBatch(
            layers = weights,
            batchX = bx,
            batchY = by,
            lossFunction = hyperparams.lossFunction,
            optimizer = hyperparams.optimizer,
            lr = hyperparams.learningRate,
            adamState = adamState,
          )
          epochLossSum += bLoss * bSize
          epochCorrect += bCorr
          batchesRun++
        }

        val trainLoss = epochLossSum / nTrain.toDouble()
        val trainAcc = epochCorrect.toDouble() / nTrain.toDouble()

        val shouldValidate = (epoch % hyperparams.validationFrequency == 0) || epoch == hyperparams.epochs
        val (valLoss, valAcc) = if (shouldValidate) {
          val eval = NativeTrainingEngine.evaluateSplit(weights, split.valX, split.valY, hyperparams.lossFunction, isClassification)
          eval.first to eval.second
        } else {
          val prev = history.lastOrNull()
          (prev?.valLoss ?: trainLoss) to (prev?.valAccuracy ?: trainAcc)
        }

        val epDur = (System.currentTimeMillis() - epStart).coerceAtLeast(1L)
        history.add(EpochMetricPoint(epoch, trainLoss, valLoss, trainAcc, valAcc, hyperparams.learningRate, epDur))

        val ckptState = SerializedModelCheckpoint(
          architectureType = model.architectureType,
          inputDim = featureColumns.size,
          outputDim = expectedOut,
          lossFunction = hyperparams.lossFunction,
          optimizerType = hyperparams.optimizer,
          featureMeans = split.featureMeans,
          featureStds = split.featureStds,
          classLabels = split.classLabels,
          layers = weights,
          adamStep = adamState.step,
          epoch = epoch,
        )
        activeWeightsCache[model.id] = ckptState

        val improved = valLoss < bestValLoss - 1e-6
        if (improved) {
          bestValLoss = valLoss
          epochsWithoutImprove = 0
        } else if (shouldValidate) {
          epochsWithoutImprove++
        }

        if (epoch % hyperparams.checkpointFrequency == 0 || epoch == hyperparams.epochs || improved) {
          val ckpt = persistCheckpointInternal(
            projectId = model.projectId,
            model = model,
            jobId = jobId,
            ckptState = ckptState,
            trainLoss = trainLoss,
            valLoss = valLoss,
            valAccuracy = valAcc,
            isBest = improved,
            source = source,
          )
          latestCheckpointId = ckpt.id
        }

        appendLog("Epoch $epoch/${hyperparams.epochs} | train_loss=${"%.4f".format(trainLoss)} val_loss=${"%.4f".format(valLoss)} train_acc=${"%.3f".format(trainAcc)} val_acc=${"%.3f".format(valAcc)} (${epDur}ms)")

        val updatedJob = trainingJobDao.getById(jobId)!!.copy(
          status = JobStatus.RUNNING.name,
          currentEpoch = epoch,
          totalEpochs = hyperparams.epochs,
          currentBatch = batchesRun,
          totalBatches = totalBatches,
          currentLr = hyperparams.learningRate,
          trainLoss = trainLoss,
          valLoss = valLoss,
          trainAccuracy = trainAcc,
          valAccuracy = valAcc,
          bestValLoss = bestValLoss,
          metricsHistoryJson = TrainingJsonCodec.encodeMetricsHistory(history),
          logsText = logs.toString(),
          durationMs = System.currentTimeMillis() - t0,
          updatedAtMs = System.currentTimeMillis(),
        )
        trainingJobDao.upsert(updatedJob)
        ctxReport(epoch.toFloat() / hyperparams.epochs.coerceAtLeast(1), "Epoch $epoch/${hyperparams.epochs} loss=${"%.4f".format(trainLoss)}")

        if (hyperparams.earlyStoppingPatience > 0 && epochsWithoutImprove >= hyperparams.earlyStoppingPatience) {
          appendLog("[Early Stopping] Triggered at epoch $epoch (no val improvement for ${hyperparams.earlyStoppingPatience} checks)")
          break
        }
      }

      // Evaluate test split automatically at end of run
      val testEval = NativeTrainingEngine.evaluateSplit(weights, split.testX, split.testY, hyperparams.lossFunction, isClassification)
      appendLog("[Test Eval] test_loss=${"%.4f".format(testEval.first)} test_acc=${"%.3f".format(testEval.second)} rmse=${"%.4f".format(testEval.third.second)}")
      appendLog("[Done] Training complete (${history.size} epochs)")

      val now = System.currentTimeMillis()
      val finalModel = model.copy(
        inputDim = featureColumns.size,
        outputDim = expectedOut,
        layersJson = TrainingJsonCodec.encodeLayers(alignedLayers),
        parameterCount = totalParams,
        status = "TRAINED",
        latestCheckpointId = latestCheckpointId ?: model.latestCheckpointId,
        updatedAtMs = now,
        revision = model.revision + 1L,
      )
      trainingModelDao.upsert(finalModel)

      val finalJob = trainingJobDao.getById(jobId)!!.copy(
        status = JobStatus.COMPLETED.name,
        logsText = logs.toString(),
        durationMs = now - t0,
        updatedAtMs = now,
        endedAtMs = now,
      )
      trainingJobDao.upsert(finalJob)

      eventBus.emit(
        type = EventType.TRAINING_COMPLETED,
        source = source,
        summary = "Training completed for '${model.name}': val_loss=${"%.4f".format(finalJob.valLoss)}, val_acc=${"%.1f".format(finalJob.valAccuracy * 100)}%",
        projectId = model.projectId,
        resourceId = jobId,
      )
      return JSONObject().apply {
        put("job_id", jobId)
        put("status", "COMPLETED")
        put("final_train_loss", finalJob.trainLoss)
        put("final_val_loss", finalJob.valLoss)
        put("final_val_acc", finalJob.valAccuracy)
        put("latest_checkpoint_id", latestCheckpointId)
      }.toString()
    } catch (ce: CancellationException) {
      val now = System.currentTimeMillis()
      appendLog("[Stopped] Training cancelled at user/MCP request.")
      // Save recovery checkpoint if we have weights in memory
      activeWeightsCache[model.id]?.let { ckptState ->
        runCatching {
          persistCheckpointInternal(
            projectId = model.projectId,
            model = model,
            jobId = jobId,
            ckptState = ckptState,
            trainLoss = trainingJobDao.getById(jobId)?.trainLoss ?: 0.0,
            valLoss = trainingJobDao.getById(jobId)?.valLoss ?: 0.0,
            valAccuracy = trainingJobDao.getById(jobId)?.valAccuracy ?: 0.0,
            isBest = false,
            source = source,
          )
        }
      }
      trainingJobDao.getById(jobId)?.let { cur ->
        trainingJobDao.upsert(cur.copy(status = JobStatus.CANCELLED.name, logsText = logs.toString(), durationMs = now - t0, updatedAtMs = now, endedAtMs = now))
      }
      eventBus.emit(type = EventType.TRAINING_STOPPED, source = source, summary = "Stopped training '${model.name}'", projectId = model.projectId, resourceId = jobId)
      throw ce
    } catch (t: Throwable) {
      val now = System.currentTimeMillis()
      val tb = t.stackTraceToString()
      appendLog("[Error] ${t.message}")
      trainingJobDao.getById(jobId)?.let { cur ->
        trainingJobDao.upsert(cur.copy(status = JobStatus.FAILED.name, logsText = logs.toString(), errorTraceback = tb, durationMs = now - t0, updatedAtMs = now, endedAtMs = now))
      }
      eventBus.emit(type = EventType.TRAINING_FAILED, source = source, summary = "Training failed '${model.name}': ${t.message}", projectId = model.projectId, resourceId = jobId)
      return JSONObject().put("error", t.message ?: "unknown").toString()
    } finally {
      stopFlags.remove(jobId)
      pauseFlags.remove(jobId)
    }
  }

  private suspend fun executePythonTraining(
    jobId: String,
    model: TrainingModelEntity,
    datasetId: String,
    featureColumns: List<String>,
    labelColumn: String,
    splitConfig: SplitConfig,
    hyperparams: TrainingHyperparams,
    source: EventSource,
    ctxReport: suspend (Float, String) -> Unit,
  ): String {
    val exec = pythonExecutor
      ?: throw IllegalStateException("Python training executor is not attached")
    val t0 = System.currentTimeMillis()
    val payload = JSONObject().apply {
      put("job_id", jobId)
      put("training_model_id", model.id)
      put("dataset_id", datasetId)
      put("feature_columns", JSONArray(featureColumns))
      put("label_column", labelColumn)
      put("split_config", JSONObject(TrainingJsonCodec.encodeSplit(splitConfig)))
      put("hyperparams", JSONObject(TrainingJsonCodec.encodeHyperparams(hyperparams)))
      put("layers", JSONArray(model.layersJson))
    }

    val runnerCode = """
      import json
      import execlab.training as tr
      cfg = json.loads(${JSONObject.quote(payload.toString())})
      res = tr.run_managed_training_job(cfg)
      _result = res
    """.trimIndent()

    val (exitCode, output) = exec(model.projectId, runnerCode, "[]")
    val now = System.currentTimeMillis()
    val cur = trainingJobDao.getById(jobId)
    if (exitCode != 0 && cur != null && cur.status == JobStatus.RUNNING.name) {
      trainingJobDao.upsert(
        cur.copy(
          status = JobStatus.FAILED.name,
          errorTraceback = output,
          logsText = cur.logsText + "\n" + output,
          durationMs = now - t0,
          updatedAtMs = now,
          endedAtMs = now,
        )
      )
      eventBus.emit(type = EventType.TRAINING_FAILED, source = source, summary = "Python training failed: ${model.name}", projectId = model.projectId, resourceId = jobId)
    } else if (cur != null && cur.status == JobStatus.RUNNING.name) {
      trainingJobDao.upsert(
        cur.copy(
          status = JobStatus.COMPLETED.name,
          logsText = cur.logsText + "\n" + output,
          durationMs = now - t0,
          updatedAtMs = now,
          endedAtMs = now,
        )
      )
      ctxReport(1f, "Python NumPy training completed")
    }
    return output
  }

  suspend fun pauseTraining(jobId: String, source: EventSource = EventSource.UI): Boolean {
    pauseFlags[jobId]?.set(true)
    val job = trainingJobDao.getById(jobId) ?: return false
    if (job.status == JobStatus.RUNNING.name) {
      trainingJobDao.upsert(job.copy(status = "PAUSED", updatedAtMs = System.currentTimeMillis()))
      eventBus.emit(type = EventType.TRAINING_PROGRESS, source = source, summary = "Paused training job $jobId", projectId = job.projectId, resourceId = jobId)
      return true
    }
    return false
  }

  suspend fun resumeTraining(jobId: String, source: EventSource = EventSource.UI): TrainingJobEntity? {
    val flag = pauseFlags[jobId]
    val job = trainingJobDao.getById(jobId) ?: return null
    if (flag != null && job.status == "PAUSED") {
      flag.set(false)
      val resumed = job.copy(status = JobStatus.RUNNING.name, updatedAtMs = System.currentTimeMillis())
      trainingJobDao.upsert(resumed)
      eventBus.emit(type = EventType.TRAINING_PROGRESS, source = source, summary = "Resumed training job $jobId", projectId = job.projectId, resourceId = jobId)
      return resumed
    }
    // Recover an interrupted/cancelled job from latest checkpoint
    val model = getModel(job.trainingModelId) ?: return null
    val ckptId = model.latestCheckpointId ?: checkpointDao.getForModel(model.id).firstOrNull()?.id
    val features = JSONArray(job.featureColumnsJson).let { a -> List(a.length()) { a.getString(it) } }
    return startTraining(
      projectId = job.projectId,
      trainingModelId = job.trainingModelId,
      datasetId = job.datasetId,
      featureColumns = features,
      labelColumn = job.labelColumn,
      splitConfig = TrainingJsonCodec.parseSplit(job.splitConfigJson),
      hyperparams = TrainingJsonCodec.parseHyperparams(job.hyperparamsJson),
      enginePath = job.enginePath,
      resumeFromCheckpointId = ckptId,
      waitForCompletion = false,
      source = source,
    )
  }

  suspend fun stopTraining(jobId: String, source: EventSource = EventSource.UI): Boolean {
    stopFlags[jobId]?.set(true)
    pauseFlags[jobId]?.set(false)
    val job = trainingJobDao.getById(jobId) ?: return false
    if (job.status == JobStatus.RUNNING.name || job.status == "PAUSED" || job.status == JobStatus.QUEUED.name) {
      val now = System.currentTimeMillis()
      trainingJobDao.upsert(job.copy(status = JobStatus.CANCELLED.name, updatedAtMs = now, endedAtMs = now))
      eventBus.emit(type = EventType.TRAINING_STOPPED, source = source, summary = "Stopped training job $jobId", projectId = job.projectId, resourceId = jobId)
      return true
    }
    return false
  }

  suspend fun saveManualCheckpoint(
    trainingModelId: String,
    jobId: String = "",
    source: EventSource = EventSource.UI,
  ): TrainingCheckpointEntity = withContext(Dispatchers.IO) {
    val model = getModel(trainingModelId) ?: throw IllegalArgumentException("Training model not found: $trainingModelId")
    val cached = activeWeightsCache[model.id] ?: run {
      val existingPath = model.latestCheckpointId?.let { checkpointDao.getById(it)?.weightsFilePath }
      if (existingPath != null && File(existingPath).exists()) {
        NativeTrainingEngine.decodeCheckpointJson(File(existingPath).readText())
      } else {
        val layers = TrainingJsonCodec.parseLayers(model.layersJson)
        SerializedModelCheckpoint(
          architectureType = model.architectureType,
          inputDim = model.inputDim,
          outputDim = model.outputDim,
          lossFunction = model.lossFunction,
          optimizerType = model.optimizerType,
          featureMeans = DoubleArray(model.inputDim),
          featureStds = DoubleArray(model.inputDim) { 1.0 },
          classLabels = emptyList(),
          layers = NativeTrainingEngine.initializeWeights(layers, 42L),
          epoch = 0,
        )
      }
    }
    val job = if (jobId.isNotBlank()) trainingJobDao.getById(jobId) else trainingJobDao.getAll().firstOrNull { it.trainingModelId == model.id }
    persistCheckpointInternal(
      projectId = model.projectId,
      model = model,
      jobId = job?.id ?: "manual",
      ckptState = cached,
      trainLoss = job?.trainLoss ?: 0.0,
      valLoss = job?.valLoss ?: 0.0,
      valAccuracy = job?.valAccuracy ?: 0.0,
      isBest = false,
      source = source,
    )
  }

  suspend fun saveCheckpointFromPython(
    trainingModelId: String,
    jobId: String,
    epoch: Int,
    checkpointJson: String,
    trainLoss: Double,
    valLoss: Double,
    valAccuracy: Double,
    isBest: Boolean,
  ): TrainingCheckpointEntity = withContext(Dispatchers.IO) {
    val model = getModel(trainingModelId) ?: throw IllegalArgumentException("Training model not found: $trainingModelId")
    val ckptId = IdGenerator.newId("ckpt")
    val file = File(checkpointsRoot, "$ckptId.json")
    file.writeText(checkpointJson)
    val now = System.currentTimeMillis()
    val entity = TrainingCheckpointEntity(
      id = ckptId,
      projectId = model.projectId,
      trainingModelId = model.id,
      trainingJobId = jobId,
      epoch = epoch,
      weightsFilePath = file.absolutePath,
      format = "execlab_ckpt_json",
      trainLoss = trainLoss,
      valLoss = valLoss,
      valAccuracy = valAccuracy,
      parameterCount = model.parameterCount,
      metricsSnapshotJson = JSONObject().put("train_loss", trainLoss).put("val_loss", valLoss).put("val_acc", valAccuracy).toString(),
      isBest = isBest,
      createdAtMs = now,
    )
    checkpointDao.upsert(entity)
    trainingModelDao.upsert(model.copy(latestCheckpointId = ckptId, status = "TRAINED", updatedAtMs = now))
    runCatching {
      activeWeightsCache[model.id] = NativeTrainingEngine.decodeCheckpointJson(checkpointJson)
    }
    entity
  }

  suspend fun updatePythonTrainingProgress(
    jobId: String,
    epoch: Int,
    totalEpochs: Int,
    trainLoss: Double,
    valLoss: Double,
    trainAcc: Double,
    valAcc: Double,
    lr: Double,
    logLine: String,
  ) {
    val job = trainingJobDao.getById(jobId) ?: return
    val hist = TrainingJsonCodec.parseMetricsHistory(job.metricsHistoryJson).toMutableList()
    hist.add(EpochMetricPoint(epoch, trainLoss, valLoss, trainAcc, valAcc, lr, 0L))
    val best = minOf(job.bestValLoss, valLoss)
    trainingJobDao.upsert(
      job.copy(
        currentEpoch = epoch,
        totalEpochs = totalEpochs,
        currentLr = lr,
        trainLoss = trainLoss,
        valLoss = valLoss,
        trainAccuracy = trainAcc,
        valAccuracy = valAcc,
        bestValLoss = best,
        metricsHistoryJson = TrainingJsonCodec.encodeMetricsHistory(hist),
        logsText = if (logLine.isBlank()) job.logsText else job.logsText + logLine + "\n",
        updatedAtMs = System.currentTimeMillis(),
      )
    )
  }

  fun isStopRequested(jobId: String): Boolean = stopFlags[jobId]?.get() == true

  suspend fun loadCheckpoint(checkpointId: String, source: EventSource = EventSource.UI): SerializedModelCheckpoint =
    withContext(Dispatchers.IO) {
      val ckpt = checkpointDao.getById(checkpointId) ?: throw IllegalArgumentException("Checkpoint not found: $checkpointId")
      val file = File(ckpt.weightsFilePath)
      require(file.exists()) { "Checkpoint file missing on disk: ${file.name}" }
      val decoded = NativeTrainingEngine.decodeCheckpointJson(file.readText())
      activeWeightsCache[ckpt.trainingModelId] = decoded
      getModel(ckpt.trainingModelId)?.let { m ->
        trainingModelDao.upsert(m.copy(latestCheckpointId = ckpt.id, updatedAtMs = System.currentTimeMillis()))
      }
      eventBus.emit(
        type = EventType.CHECKPOINT_SAVED,
        source = source,
        summary = "Loaded checkpoint ${ckpt.id} (epoch ${ckpt.epoch})",
        projectId = ckpt.projectId,
        resourceId = ckpt.id,
      )
      decoded
    }

  suspend fun evaluateModel(
    trainingModelId: String,
    checkpointId: String? = null,
    datasetId: String? = null,
    splitName: String = "test",
    source: EventSource = EventSource.UI,
  ): TrainingEvaluationResult = withContext(Dispatchers.IO) {
    val model = getModel(trainingModelId) ?: throw IllegalArgumentException("Training model not found: $trainingModelId")
    val ckptEntity = checkpointId?.let { checkpointDao.getById(it) }
      ?: model.latestCheckpointId?.let { checkpointDao.getById(it) }
      ?: checkpointDao.getForModel(model.id).firstOrNull()
      ?: throw IllegalArgumentException("No saved checkpoint found for '${model.name}'. Train the model first.")

    val ckpt = NativeTrainingEngine.decodeCheckpointJson(File(ckptEntity.weightsFilePath).readText())
    val lastJob = trainingJobDao.getAll().firstOrNull { it.trainingModelId == model.id }
    val targetDatasetId = datasetId ?: lastJob?.datasetId
      ?: throw IllegalArgumentException("No dataset specified or recorded for evaluation")

    val preview = datasetService.previewDataset(targetDatasetId, offset = 0, limit = 10000)
    val featureCols = lastJob?.let {
      val arr = JSONArray(it.featureColumnsJson)
      List(arr.length()) { idx -> arr.getString(idx) }
    } ?: preview.headers.dropLast(1)
    val labelCol = lastJob?.labelColumn ?: preview.headers.last()
    val splitCfg = lastJob?.let { TrainingJsonCodec.parseSplit(it.splitConfigJson) } ?: SplitConfig()
    val hyper = lastJob?.let { TrainingJsonCodec.parseHyperparams(it.hyperparamsJson) } ?: TrainingHyperparams()
    val isClassification = ckpt.architectureType != "mlp_regressor" && ckpt.lossFunction != "mse"

    val split = NativeTrainingEngine.prepareTabularDataset(
      headers = preview.headers,
      rows = preview.rows,
      featureColumns = featureCols,
      labelColumn = labelCol,
      splitConfig = splitCfg,
      isClassification = isClassification,
      seed = hyper.seed,
    )
    val (xs, ys) = when (splitName.lowercase()) {
      "train" -> split.trainX to split.trainY
      "val" -> split.valX to split.valY
      else -> split.testX to split.testY
    }

    val (loss, acc, errPair) = NativeTrainingEngine.evaluateSplit(
      layers = ckpt.layers,
      xs = xs,
      ys = ys,
      lossFunction = ckpt.lossFunction,
      isClassification = isClassification,
    )

    eventBus.emit(
      type = EventType.TRAINING_EVALUATED,
      source = source,
      summary = "Evaluated '${model.name}' on $splitName (${xs.size} samples): loss=${"%.4f".format(loss)}, acc=${"%.1f".format(acc * 100)}%",
      projectId = model.projectId,
      resourceId = ckptEntity.id,
    )

    TrainingEvaluationResult(
      trainingModelId = model.id,
      checkpointId = ckptEntity.id,
      datasetId = targetDatasetId,
      splitName = splitName,
      sampleCount = xs.size,
      loss = loss,
      accuracy = acc,
      mae = errPair.first,
      rmse = errPair.second,
    )
  }

  private suspend fun persistCheckpointInternal(
    projectId: String,
    model: TrainingModelEntity,
    jobId: String,
    ckptState: SerializedModelCheckpoint,
    trainLoss: Double,
    valLoss: Double,
    valAccuracy: Double,
    isBest: Boolean,
    source: EventSource,
  ): TrainingCheckpointEntity {
    val ckptId = IdGenerator.newId("ckpt")
    val file = File(checkpointsRoot, "$ckptId.json")
    file.writeText(NativeTrainingEngine.encodeCheckpointJson(ckptState))
    val now = System.currentTimeMillis()
    val entity = TrainingCheckpointEntity(
      id = ckptId,
      projectId = projectId,
      trainingModelId = model.id,
      trainingJobId = jobId,
      epoch = ckptState.epoch,
      weightsFilePath = file.absolutePath,
      format = ckptState.format,
      trainLoss = trainLoss,
      valLoss = valLoss,
      valAccuracy = valAccuracy,
      parameterCount = model.parameterCount,
      metricsSnapshotJson = JSONObject().apply {
        put("epoch", ckptState.epoch)
        put("train_loss", trainLoss)
        put("val_loss", valLoss)
        put("val_acc", valAccuracy)
      }.toString(),
      isBest = isBest,
      createdAtMs = now,
    )
    checkpointDao.upsert(entity)
    trainingModelDao.upsert(model.copy(latestCheckpointId = ckptId, updatedAtMs = now))
    eventBus.emit(
      type = EventType.CHECKPOINT_SAVED,
      source = source,
      summary = "Saved checkpoint ep=${ckptState.epoch} for '${model.name}' (${if (isBest) "BEST" else "periodic"})",
      projectId = projectId,
      resourceId = ckptId,
    )
    return entity
  }
}
