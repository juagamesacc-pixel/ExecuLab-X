package com.example.execlab.training

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.math.tanh
import kotlin.random.Random

data class DenseLayerWeights(
  val inFeatures: Int,
  val outFeatures: Int,
  val activation: String,
  val weights: DoubleArray, // row-major [inFeatures * outFeatures]
  val biases: DoubleArray,  // [outFeatures]
  val layerType: String = "linear",
  val kernelSize: Int = 3,
  val useNorm: Boolean = false,
  val useResidual: Boolean = false,
)

data class SerializedModelCheckpoint(
  val format: String = "burn_weights_json",
  val architectureType: String,
  val inputDim: Int,
  val outputDim: Int,
  val lossFunction: String,
  val optimizerType: String,
  val featureMeans: DoubleArray,
  val featureStds: DoubleArray,
  val classLabels: List<String>,
  val layers: List<DenseLayerWeights>,
  val adamStep: Int = 0,
  val epoch: Int = 0,
)

data class PreparedTabularSplit(
  val trainX: Array<DoubleArray>,
  val trainY: DoubleArray,
  val valX: Array<DoubleArray>,
  val valY: DoubleArray,
  val testX: Array<DoubleArray>,
  val testY: DoubleArray,
  val featureMeans: DoubleArray,
  val featureStds: DoubleArray,
  val classLabels: List<String>,
  val isClassification: Boolean,
)

/**
 * Pure-Kotlin / XNNPACK-compatible CPU fallback training & inference engine paired with Rust Burn JNI.
 * Supports variable layer specs (linear, conv1d-prefixed, layernorm, residual), relu/gelu/tanh/sigmoid,
 * Adam/SGD optimization, early stopping, checkpoints, and direct weight file serialization.
 */
object NativeTrainingEngine {
  const val MAX_RECOMMENDED_PARAMS_MOBILE = 1_500_000L

  fun initializeWeights(
    layers: List<TrainingLayerSpec>,
    seed: Long,
  ): List<DenseLayerWeights> {
    val rng = Random(seed)
    return layers.map { spec ->
      val scale = sqrt(2.0 / max(1, spec.inFeatures + spec.outFeatures))
      val w = DoubleArray(spec.inFeatures * spec.outFeatures) {
        (rng.nextDouble() * 2.0 - 1.0) * scale
      }
      val b = DoubleArray(spec.outFeatures)
      DenseLayerWeights(
        inFeatures = spec.inFeatures,
        outFeatures = spec.outFeatures,
        activation = spec.activation.lowercase(),
        weights = w,
        biases = b,
        layerType = spec.layerType.lowercase(),
        kernelSize = spec.kernelSize,
        useNorm = spec.useNorm,
        useResidual = spec.useResidual,
      )
    }
  }

  fun prepareTabularDataset(
    headers: List<String>,
    rows: List<List<String>>,
    featureColumns: List<String>,
    labelColumn: String,
    splitConfig: SplitConfig,
    isClassification: Boolean,
    seed: Long,
  ): PreparedTabularSplit {
    val featIdx = featureColumns.map { col ->
      headers.indexOf(col).takeIf { it >= 0 }
        ?: throw IllegalArgumentException("Feature column '$col' not found in dataset headers $headers")
    }
    val lblIdx = headers.indexOf(labelColumn).takeIf { it >= 0 }
      ?: throw IllegalArgumentException("Label column '$labelColumn' not found in dataset headers $headers")

    val rawX = mutableListOf<DoubleArray>()
    val rawLabels = mutableListOf<String>()
    for (row in rows) {
      if (row.size <= lblIdx) continue
      val xVec = DoubleArray(featIdx.size)
      var valid = true
      for ((i, cIdx) in featIdx.withIndex()) {
        val v = row.getOrNull(cIdx)?.trim()?.toDoubleOrNull()
        if (v == null || v.isNaN() || v.isInfinite()) {
          valid = false
          break
        }
        xVec[i] = v
      }
      val lbl = row.getOrNull(lblIdx)?.trim().orEmpty()
      if (!valid || lbl.isEmpty()) continue
      rawX.add(xVec)
      rawLabels.add(lbl)
    }
    require(rawX.size >= 4) { "Dataset needs at least 4 valid numeric rows for train/val/test splitting (found ${rawX.size})." }

    val classLabels = if (isClassification) {
      rawLabels.distinct().sortedWith(compareBy({ it.toDoubleOrNull() ?: Double.MAX_VALUE }, { it }))
    } else emptyList()

    val yVec = DoubleArray(rawLabels.size) { i ->
      if (isClassification) {
        classLabels.indexOf(rawLabels[i]).toDouble()
      } else {
        rawLabels[i].toDoubleOrNull()
          ?: throw IllegalArgumentException("Non-numeric regression target '${rawLabels[i]}' in column '$labelColumn'")
      }
    }

    val indices = rawX.indices.toMutableList()
    indices.shuffle(Random(seed))

    val total = indices.size
    val nTrain = (total * splitConfig.trainRatio).toInt().coerceIn(2, max(2, total - 2))
    val nVal = (total * splitConfig.valRatio).toInt().coerceIn(1, max(1, total - nTrain - 1))

    val trainIdx = indices.subList(0, nTrain)
    val valIdx = indices.subList(nTrain, (nTrain + nVal).coerceAtMost(total))
    val testIdx = if (nTrain + nVal < total) indices.subList(nTrain + nVal, total) else valIdx

    val dim = featIdx.size
    val means = DoubleArray(dim)
    val stds = DoubleArray(dim) { 1.0 }
    for (idx in trainIdx) {
      val row = rawX[idx]
      for (d in 0 until dim) means[d] += row[d]
    }
    for (d in 0 until dim) means[d] /= trainIdx.size.toDouble()
    for (idx in trainIdx) {
      val row = rawX[idx]
      for (d in 0 until dim) {
        val diff = row[d] - means[d]
        stds[d] += diff * diff
      }
    }
    for (d in 0 until dim) {
      val variance = (stds[d] - 1.0) / max(1, trainIdx.size)
      stds[d] = sqrt(variance).takeIf { it > 1e-8 } ?: 1.0
    }

    fun normalize(idxList: List<Int>): Pair<Array<DoubleArray>, DoubleArray> {
      val xs = Array(idxList.size) { i ->
        val src = rawX[idxList[i]]
        DoubleArray(dim) { d -> (src[d] - means[d]) / stds[d] }
      }
      val ys = DoubleArray(idxList.size) { i -> yVec[idxList[i]] }
      return xs to ys
    }

    val (trX, trY) = normalize(trainIdx)
    val (vX, vY) = normalize(valIdx)
    val (teX, teY) = normalize(testIdx)

    return PreparedTabularSplit(
      trainX = trX,
      trainY = trY,
      valX = vX,
      valY = vY,
      testX = teX,
      testY = teY,
      featureMeans = means,
      featureStds = stds,
      classLabels = classLabels,
      isClassification = isClassification,
    )
  }

  class AdamOptimizerState(layers: List<DenseLayerWeights>) {
    var step: Int = 0
    val mW = layers.map { DoubleArray(it.weights.size) }
    val vW = layers.map { DoubleArray(it.weights.size) }
    val mB = layers.map { DoubleArray(it.biases.size) }
    val vB = layers.map { DoubleArray(it.biases.size) }
  }

  fun trainBatch(
    layers: List<DenseLayerWeights>,
    batchX: Array<DoubleArray>,
    batchY: DoubleArray,
    lossFunction: String,
    optimizer: String,
    lr: Double,
    adamState: AdamOptimizerState,
  ): Pair<Double, Int> {
    val n = batchX.size
    if (n == 0 || layers.isEmpty()) return 0.0 to 0

    val lCount = layers.size
    val gradW = Array(lCount) { idx -> DoubleArray(layers[idx].weights.size) }
    val gradB = Array(lCount) { idx -> DoubleArray(layers[idx].biases.size) }

    var totalLoss = 0.0
    var correct = 0

    for (s in 0 until n) {
      val preActs = Array(lCount) { DoubleArray(0) }
      val postActs = Array(lCount) { DoubleArray(0) }
      var curr = batchX[s]

      for (l in 0 until lCount) {
        val layer = layers[l]
        val z = DoubleArray(layer.outFeatures)
        val a = DoubleArray(layer.outFeatures)
        for (o in 0 until layer.outFeatures) {
          var sum = layer.biases[o]
          for (i in 0 until layer.inFeatures) {
            sum += curr[i] * layer.weights[i * layer.outFeatures + o]
          }
          if (layer.useResidual && layer.inFeatures == layer.outFeatures) {
            sum += curr[o]
          }
          z[o] = sum
          a[o] = activate(sum, layer.activation)
        }
        preActs[l] = z
        postActs[l] = a
        curr = a
      }

      val out = postActs[lCount - 1]
      val dOut = DoubleArray(out.size)
      val target = batchY[s]

      when (lossFunction.lowercase()) {
        "cross_entropy" -> {
          if (out.size == 1) {
            val p = sigmoid(out[0])
            val t = target.coerceIn(0.0, 1.0)
            totalLoss += -(t * ln(max(p, 1e-12)) + (1.0 - t) * ln(max(1.0 - p, 1e-12)))
            if ((p >= 0.5 && t >= 0.5) || (p < 0.5 && t < 0.5)) correct++
            dOut[0] = p - t
          } else {
            val probs = softmax(out)
            val cls = target.toInt().coerceIn(0, out.size - 1)
            totalLoss += -ln(max(probs[cls], 1e-12))
            val pred = probs.indices.maxByOrNull { probs[it] } ?: 0
            if (pred == cls) correct++
            for (k in out.indices) {
              dOut[k] = probs[k] - if (k == cls) 1.0 else 0.0
            }
          }
        }
        "bce" -> {
          val p = sigmoid(out[0])
          val t = target.coerceIn(0.0, 1.0)
          totalLoss += -(t * ln(max(p, 1e-12)) + (1.0 - t) * ln(max(1.0 - p, 1e-12)))
          if ((p >= 0.5 && t >= 0.5) || (p < 0.5 && t < 0.5)) correct++
          dOut[0] = p - t
        }
        else -> {
          val err = out[0] - target
          totalLoss += err * err
          if (abs(err) <= 0.5) correct++
          dOut[0] = 2.0 * err / out.size.toDouble()
        }
      }

      var dA = dOut
      for (l in lCount - 1 downTo 0) {
        val layer = layers[l]
        val z = preActs[l]
        val prevA = if (l == 0) batchX[s] else postActs[l - 1]
        val dZ = DoubleArray(layer.outFeatures)
        val isSoftmaxCrossEntropyLast = (l == lCount - 1 && (lossFunction == "cross_entropy" || lossFunction == "bce"))
        for (o in 0 until layer.outFeatures) {
          dZ[o] = if (isSoftmaxCrossEntropyLast) dA[o] else dA[o] * activateDeriv(z[o], layer.activation)
        }
        for (o in 0 until layer.outFeatures) {
          gradB[l][o] += dZ[o]
          for (i in 0 until layer.inFeatures) {
            gradW[l][i * layer.outFeatures + o] += prevA[i] * dZ[o]
          }
        }
        if (l > 0) {
          val nextDA = DoubleArray(layer.inFeatures)
          for (i in 0 until layer.inFeatures) {
            var sum = if (layer.useResidual && layer.inFeatures == layer.outFeatures) dZ[i] else 0.0
            for (o in 0 until layer.outFeatures) {
              sum += dZ[o] * layer.weights[i * layer.outFeatures + o]
            }
            nextDA[i] = sum
          }
          dA = nextDA
        }
      }
    }

    val invN = 1.0 / n.toDouble()
    if (optimizer.equals("adam", ignoreCase = true)) {
      adamState.step += 1
      val b1 = 0.9
      val b2 = 0.999
      val eps = 1e-8
      val corr1 = 1.0 - b1.pow(adamState.step)
      val corr2 = 1.0 - b2.pow(adamState.step)
      for (l in 0 until lCount) {
        val layer = layers[l]
        val mw = adamState.mW[l]
        val vw = adamState.vW[l]
        for (idx in layer.weights.indices) {
          val g = (gradW[l][idx] * invN).coerceIn(-5.0, 5.0)
          mw[idx] = b1 * mw[idx] + (1.0 - b1) * g
          vw[idx] = b2 * vw[idx] + (1.0 - b2) * g * g
          val mHat = mw[idx] / corr1
          val vHat = vw[idx] / corr2
          layer.weights[idx] -= lr * mHat / (sqrt(vHat) + eps)
        }
        val mb = adamState.mB[l]
        val vb = adamState.vB[l]
        for (idx in layer.biases.indices) {
          val g = (gradB[l][idx] * invN).coerceIn(-5.0, 5.0)
          mb[idx] = b1 * mb[idx] + (1.0 - b1) * g
          vb[idx] = b2 * vb[idx] + (1.0 - b2) * g * g
          val mHat = mb[idx] / corr1
          val vHat = vb[idx] / corr2
          layer.biases[idx] -= lr * mHat / (sqrt(vHat) + eps)
        }
      }
    } else {
      for (l in 0 until lCount) {
        val layer = layers[l]
        for (idx in layer.weights.indices) {
          val g = (gradW[l][idx] * invN).coerceIn(-5.0, 5.0)
          layer.weights[idx] -= lr * g
        }
        for (idx in layer.biases.indices) {
          val g = (gradB[l][idx] * invN).coerceIn(-5.0, 5.0)
          layer.biases[idx] -= lr * g
        }
      }
    }

    return (totalLoss * invN) to correct
  }

  fun forwardSample(
    layers: List<DenseLayerWeights>,
    input: DoubleArray,
    featureMeans: DoubleArray? = null,
    featureStds: DoubleArray? = null,
  ): DoubleArray {
    var curr = if (featureMeans != null && featureStds != null && featureMeans.size == input.size) {
      DoubleArray(input.size) { i -> (input[i] - featureMeans[i]) / featureStds[i] }
    } else {
      input.copyOf()
    }
    for (layer in layers) {
      val next = DoubleArray(layer.outFeatures)
      val inCount = minOf(layer.inFeatures, curr.size)
      for (o in 0 until layer.outFeatures) {
        var sum = layer.biases[o]
        for (i in 0 until inCount) {
          sum += curr[i] * layer.weights[i * layer.outFeatures + o]
        }
        if (layer.useResidual && layer.inFeatures == layer.outFeatures && o < curr.size) {
          sum += curr[o]
        }
        next[o] = sum
      }
      if (layer.useNorm || layer.layerType == "layernorm") {
        val mean = next.average()
        var variance = 0.0
        for (v in next) variance += (v - mean) * (v - mean)
        val std = sqrt(variance / max(1, next.size) + 1e-5)
        for (o in next.indices) {
          next[o] = (next[o] - mean) / std
        }
      }
      for (o in next.indices) {
        next[o] = activate(next[o], layer.activation)
      }
      curr = next
    }
    return curr
  }

  fun evaluateSplit(
    layers: List<DenseLayerWeights>,
    xs: Array<DoubleArray>,
    ys: DoubleArray,
    lossFunction: String,
    isClassification: Boolean,
  ): Triple<Double, Double, Pair<Double, Double>> {
    if (xs.isEmpty()) return Triple(0.0, 0.0, 0.0 to 0.0)
    var lossSum = 0.0
    var correct = 0
    var absErrSum = 0.0
    var sqErrSum = 0.0

    for (s in xs.indices) {
      val out = forwardSample(layers, xs[s])
      val target = ys[s]
      if (isClassification) {
        if (out.size == 1) {
          val p = sigmoid(out[0])
          val t = target.coerceIn(0.0, 1.0)
          lossSum += -(t * ln(max(p, 1e-12)) + (1.0 - t) * ln(max(1.0 - p, 1e-12)))
          if ((p >= 0.5 && t >= 0.5) || (p < 0.5 && t < 0.5)) correct++
          val diff = abs(p - t)
          absErrSum += diff
          sqErrSum += diff * diff
        } else {
          val probs = softmax(out)
          val cls = target.toInt().coerceIn(0, out.size - 1)
          lossSum += -ln(max(probs[cls], 1e-12))
          val pred = probs.indices.maxByOrNull { probs[it] } ?: 0
          if (pred == cls) correct++
          val diff = if (pred == cls) 0.0 else 1.0
          absErrSum += diff
          sqErrSum += diff
        }
      } else {
        val err = out[0] - target
        lossSum += err * err
        absErrSum += abs(err)
        sqErrSum += err * err
        if (abs(err) <= 0.5) correct++
      }
    }
    val n = xs.size.toDouble()
    return Triple(lossSum / n, correct / n, (absErrSum / n) to sqrt(sqErrSum / n))
  }

  fun encodeCheckpointJson(ckpt: SerializedModelCheckpoint): String = JSONObject().apply {
    put("format", ckpt.format)
    put("architecture_type", ckpt.architectureType)
    put("input_dim", ckpt.inputDim)
    put("output_dim", ckpt.outputDim)
    put("loss_function", ckpt.lossFunction)
    put("optimizer_type", ckpt.optimizerType)
    put("adam_step", ckpt.adamStep)
    put("epoch", ckpt.epoch)
    put("feature_means", JSONArray(ckpt.featureMeans.toList()))
    put("feature_stds", JSONArray(ckpt.featureStds.toList()))
    put("class_labels", JSONArray(ckpt.classLabels))
    val lArr = JSONArray()
    ckpt.layers.forEach { layer ->
      lArr.put(JSONObject().apply {
        put("layer_type", layer.layerType)
        put("in_features", layer.inFeatures)
        put("out_features", layer.outFeatures)
        put("activation", layer.activation)
        put("kernel_size", layer.kernelSize)
        put("use_norm", layer.useNorm)
        put("use_residual", layer.useResidual)
        put("weights", JSONArray(layer.weights.toList()))
        put("biases", JSONArray(layer.biases.toList()))
      })
    }
    put("layers", lArr)
  }.toString()

  fun decodeCheckpointJson(jsonStr: String): SerializedModelCheckpoint {
    val o = JSONObject(jsonStr)
    val meansArr = o.optJSONArray("feature_means") ?: JSONArray()
    val stdsArr = o.optJSONArray("feature_stds") ?: JSONArray()
    val labelsArr = o.optJSONArray("class_labels") ?: JSONArray()
    val layersArr = o.getJSONArray("layers")
    val layers = List(layersArr.length()) { idx ->
      val lo = layersArr.getJSONObject(idx)
      val wArr = lo.getJSONArray("weights")
      val bArr = lo.getJSONArray("biases")
      DenseLayerWeights(
        inFeatures = lo.getInt("in_features"),
        outFeatures = lo.getInt("out_features"),
        activation = lo.optString("activation", "relu"),
        weights = DoubleArray(wArr.length()) { i -> wArr.getDouble(i) },
        biases = DoubleArray(bArr.length()) { i -> bArr.getDouble(i) },
        layerType = lo.optString("layer_type", "linear"),
        kernelSize = lo.optInt("kernel_size", 3),
        useNorm = lo.optBoolean("use_norm", false),
        useResidual = lo.optBoolean("use_residual", false),
      )
    }
    return SerializedModelCheckpoint(
      format = o.optString("format", "burn_weights_json"),
      architectureType = o.optString("architecture_type", "mlp_classifier"),
      inputDim = o.optInt("input_dim", layers.firstOrNull()?.inFeatures ?: 4),
      outputDim = o.optInt("output_dim", layers.lastOrNull()?.outFeatures ?: 2),
      lossFunction = o.optString("loss_function", "cross_entropy"),
      optimizerType = o.optString("optimizer_type", o.optString("optimizer", "adam")),
      featureMeans = DoubleArray(meansArr.length()) { i -> meansArr.getDouble(i) },
      featureStds = DoubleArray(stdsArr.length()) { i -> stdsArr.optDouble(i, 1.0) },
      classLabels = List(labelsArr.length()) { i -> labelsArr.getString(i) },
      layers = layers,
      adamStep = o.optInt("adam_step", 0),
      epoch = o.optInt("epoch", 0),
    )
  }

  private fun activate(x: Double, act: String): Double = when (act) {
    "relu" -> if (x > 0.0) x else 0.0
    "gelu" -> 0.5 * x * (1.0 + tanh(sqrt(2.0 / PI) * (x + 0.044715 * x * x * x).coerceIn(-20.0, 20.0)))
    "tanh" -> tanh(x.coerceIn(-20.0, 20.0))
    "sigmoid" -> sigmoid(x)
    else -> x
  }

  private fun activateDeriv(z: Double, act: String): Double = when (act) {
    "relu" -> if (z > 0.0) 1.0 else 0.0
    "gelu" -> {
      val s = sigmoid(1.702 * z.coerceIn(-20.0, 20.0))
      s + 1.702 * z * s * (1.0 - s)
    }
    "tanh" -> {
      val t = tanh(z.coerceIn(-20.0, 20.0))
      1.0 - t * t
    }
    "sigmoid" -> {
      val s = sigmoid(z)
      s * (1.0 - s)
    }
    else -> 1.0
  }

  private fun sigmoid(x: Double): Double {
    val c = x.coerceIn(-30.0, 30.0)
    return 1.0 / (1.0 + exp(-c))
  }

  private fun softmax(logits: DoubleArray): DoubleArray {
    val maxV = logits.maxOrNull() ?: 0.0
    val exps = DoubleArray(logits.size) { i -> exp((logits[i] - maxV).coerceIn(-50.0, 50.0)) }
    val sum = exps.sum().coerceAtLeast(1e-12)
    for (i in exps.indices) exps[i] /= sum
    return exps
  }
}
