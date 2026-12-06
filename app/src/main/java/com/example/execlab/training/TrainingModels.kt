package com.example.execlab.training

import org.json.JSONArray
import org.json.JSONObject

data class TrainingLayerSpec(
  val inFeatures: Int,
  val outFeatures: Int,
  val activation: String = "relu", // relu | gelu | tanh | sigmoid | linear | softmax
  val layerType: String = "linear", // linear | conv1d | layernorm | residual
  val kernelSize: Int = 3,
  val useNorm: Boolean = false,
  val useResidual: Boolean = false,
)

data class SplitConfig(
  val trainRatio: Double = 0.7,
  val valRatio: Double = 0.15,
  val testRatio: Double = 0.15,
)

data class TrainingHyperparams(
  val batchSize: Int = 16,
  val epochs: Int = 25,
  val learningRate: Double = 0.01,
  val optimizer: String = "adam", // adam | sgd
  val lossFunction: String = "cross_entropy", // cross_entropy | mse | bce
  val seed: Long = 42L,
  val shuffle: Boolean = true,
  val validationFrequency: Int = 1,
  val checkpointFrequency: Int = 5,
  val earlyStoppingPatience: Int = 0, // 0 = disabled
)

data class EpochMetricPoint(
  val epoch: Int,
  val trainLoss: Double,
  val valLoss: Double,
  val trainAccuracy: Double,
  val valAccuracy: Double,
  val lr: Double,
  val durationMs: Long,
)

data class TrainingEvaluationResult(
  val trainingModelId: String,
  val checkpointId: String,
  val datasetId: String,
  val splitName: String,
  val sampleCount: Int,
  val loss: Double,
  val accuracy: Double,
  val mae: Double,
  val rmse: Double,
  val evaluatedAtMs: Long = System.currentTimeMillis(),
)

data class ExportInputSpec(
  val inputName: String = "features",
  val dtype: String = "float32",
  val shape: List<Long> = listOf(1L, 4L),
  val dynamicBatch: Boolean = true,
  val targetBackend: String = "auto", // auto | vulkan | xnnpack | cpu_ref
  val exportFormat: String = "weights_json", // weights_json | bundle
)

data class ExportPipelineStageResult(
  val stageNumber: Int,
  val title: String,
  val status: String, // OK | SKIPPED | FAILED
  val detail: String,
)

data class ExportModelResult(
  val trainingModelId: String,
  val checkpointId: String,
  val registeredModelId: String,
  val registeredModelName: String,
  val artifactFormat: String, // weights_json | bundle
  val artifactPath: String,
  val hostAotScriptPath: String,
  val stages: List<ExportPipelineStageResult>,
  val validationStatus: String,
)

object TrainingJsonCodec {
  fun encodeLayers(layers: List<TrainingLayerSpec>): String {
    val arr = JSONArray()
    layers.forEach { l ->
      arr.put(JSONObject().apply {
        put("layer_type", l.layerType)
        put("in_features", l.inFeatures)
        put("out_features", l.outFeatures)
        put("activation", l.activation)
        put("kernel_size", l.kernelSize)
        put("use_norm", l.useNorm)
        put("use_residual", l.useResidual)
      })
    }
    return arr.toString()
  }

  fun parseLayers(json: String): List<TrainingLayerSpec> = runCatching {
    val arr = JSONArray(json)
    List(arr.length()) { i ->
      val o = arr.getJSONObject(i)
      TrainingLayerSpec(
        inFeatures = o.optInt("in_features", 4),
        outFeatures = o.optInt("out_features", 4),
        activation = o.optString("activation", "relu"),
        layerType = o.optString("layer_type", "linear"),
        kernelSize = o.optInt("kernel_size", 3),
        useNorm = o.optBoolean("use_norm", false),
        useResidual = o.optBoolean("use_residual", false),
      )
    }
  }.getOrDefault(emptyList())

  fun buildDefaultLayers(
    architectureType: String,
    inputDim: Int,
    outputDim: Int,
    hiddenUnits: List<Int> = listOf(16, 8),
    hiddenActivation: String = "relu",
    layerType: String = when (architectureType) {
      "conv1d_sequence" -> "conv1d"
      "residual_mlp" -> "residual"
      else -> "linear"
    },
    useNorm: Boolean = architectureType == "residual_mlp" || architectureType == "text_classifier",
  ): List<TrainingLayerSpec> {
    if (architectureType == "linear_logistic") {
      return listOf(TrainingLayerSpec(inputDim, outputDim, "linear", layerType = "linear"))
    }
    val dims = listOf(inputDim) + hiddenUnits.filter { it > 0 }
    val out = mutableListOf<TrainingLayerSpec>()
    for (i in 0 until dims.size - 1) {
      val lIn = dims[i]
      val lOut = dims[i + 1]
      val isConvFirst = i == 0 && layerType == "conv1d"
      val isRes = layerType == "residual" && lIn == lOut
      out.add(
        TrainingLayerSpec(
          inFeatures = lIn,
          outFeatures = lOut,
          activation = hiddenActivation,
          layerType = if (isConvFirst) "conv1d" else if (isRes) "residual" else "linear",
          kernelSize = if (isConvFirst) 3 else 1,
          useNorm = useNorm,
          useResidual = isRes,
        )
      )
    }
    out.add(TrainingLayerSpec(dims.last(), outputDim, "linear", layerType = "linear"))
    return out
  }

  fun countParameters(layers: List<TrainingLayerSpec>): Long =
    layers.sumOf {
      val base = it.inFeatures.toLong() * it.outFeatures.toLong() + it.outFeatures.toLong()
      val convExtra = if (it.layerType == "conv1d") it.kernelSize.toLong() + 1L else 0L
      val normExtra = if (it.useNorm || it.layerType == "layernorm") it.outFeatures.toLong() * 2L else 0L
      base + convExtra + normExtra
    }

  fun encodeSplit(s: SplitConfig): String = JSONObject().apply {
    put("train_ratio", s.trainRatio)
    put("val_ratio", s.valRatio)
    put("test_ratio", s.testRatio)
  }.toString()

  fun parseSplit(json: String): SplitConfig = runCatching {
    val o = JSONObject(json)
    SplitConfig(
      trainRatio = o.optDouble("train_ratio", 0.7),
      valRatio = o.optDouble("val_ratio", 0.15),
      testRatio = o.optDouble("test_ratio", 0.15),
    )
  }.getOrDefault(SplitConfig())

  fun encodeHyperparams(h: TrainingHyperparams): String = JSONObject().apply {
    put("batch_size", h.batchSize)
    put("epochs", h.epochs)
    put("learning_rate", h.learningRate)
    put("optimizer", h.optimizer)
    put("loss_function", h.lossFunction)
    put("seed", h.seed)
    put("shuffle", h.shuffle)
    put("validation_frequency", h.validationFrequency)
    put("checkpoint_frequency", h.checkpointFrequency)
    put("early_stopping_patience", h.earlyStoppingPatience)
  }.toString()

  fun parseHyperparams(json: String): TrainingHyperparams = runCatching {
    val o = JSONObject(json)
    TrainingHyperparams(
      batchSize = o.optInt("batch_size", 16).coerceIn(1, 512),
      epochs = o.optInt("epochs", 25).coerceIn(1, 2000),
      learningRate = o.optDouble("learning_rate", 0.01).coerceIn(1e-6, 10.0),
      optimizer = o.optString("optimizer", "adam"),
      lossFunction = o.optString("loss_function", "cross_entropy"),
      seed = o.optLong("seed", 42L),
      shuffle = o.optBoolean("shuffle", true),
      validationFrequency = o.optInt("validation_frequency", 1).coerceAtLeast(1),
      checkpointFrequency = o.optInt("checkpoint_frequency", 5).coerceAtLeast(1),
      earlyStoppingPatience = o.optInt("early_stopping_patience", 0).coerceAtLeast(0),
    )
  }.getOrDefault(TrainingHyperparams())

  fun encodeMetricsHistory(list: List<EpochMetricPoint>): String {
    val arr = JSONArray()
    list.forEach { m ->
      arr.put(JSONObject().apply {
        put("epoch", m.epoch)
        put("train_loss", m.trainLoss)
        put("val_loss", m.valLoss)
        put("train_acc", m.trainAccuracy)
        put("val_acc", m.valAccuracy)
        put("lr", m.lr)
        put("duration_ms", m.durationMs)
      })
    }
    return arr.toString()
  }

  fun parseMetricsHistory(json: String): List<EpochMetricPoint> = runCatching {
    val arr = JSONArray(json)
    List(arr.length()) { i ->
      val o = arr.getJSONObject(i)
      EpochMetricPoint(
        epoch = o.optInt("epoch", i + 1),
        trainLoss = o.optDouble("train_loss", 0.0),
        valLoss = o.optDouble("val_loss", 0.0),
        trainAccuracy = o.optDouble("train_acc", 0.0),
        valAccuracy = o.optDouble("val_acc", 0.0),
        lr = o.optDouble("lr", 0.0),
        durationMs = o.optLong("duration_ms", 0L),
      )
    }
  }.getOrDefault(emptyList())

  fun defaultPythonTrainingScript(modelName: String, inputDim: Int, outputDim: Int): String = """
    import numpy as np
    import execlab

    # On-device NumPy / Burn Playground Script for '$modelName'
    datasets = execlab.datasets.list()
    print(f"Found {len(datasets)} datasets in studio")

    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, $inputDim)).astype(np.float32)
    W_true = rng.normal(size=($inputDim, $outputDim)).astype(np.float32)
    logits_true = X @ W_true
    y = np.argmax(logits_true, axis=1) if $outputDim > 1 else (logits_true[:, 0] > 0).astype(np.float32)

    if hasattr(execlab, "training"):
        res = execlab.training.train_numpy_mlp(
            X=X,
            y=y,
            hidden_dims=[16, 8],
            epochs=15,
            lr=0.05,
            task="classification" if $outputDim > 1 else "regression",
            model_name="$modelName",
        )
        print("Training summary:", res)
    else:
        print("Training SDK unavailable")
  """.trimIndent() + "\n"
}
