package com.example.execlab.model.tensor

import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import com.example.execlab.core.common.TensorDtype
import com.example.execlab.core.database.TensorDao
import com.example.execlab.core.database.TensorEntity
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.filesystem.FilesystemService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random

data class TensorStats(
  val elementCount: Long,
  val byteSize: Long,
  val min: Double,
  val max: Double,
  val mean: Double,
  val stdDev: Double,
  val histogramBins: List<Int>,
  val previewValues: List<Double>,
)

data class TensorDiffResult(
  val tensorAId: String,
  val tensorBId: String,
  val shapeMatch: Boolean,
  val elementCount: Long,
  val maxAbsDiff: Double,
  val meanAbsDiff: Double,
  val rmse: Double,
)

class TensorService(
  private val tensorDao: TensorDao,
  private val filesystemService: FilesystemService,
  private val eventBus: ApplicationEventBus,
) {
  suspend fun createTensorFromDoubles(
    projectId: String,
    name: String,
    shape: List<Long>,
    dtype: TensorDtype,
    values: DoubleArray,
    source: EventSource = EventSource.UI,
  ): TensorEntity = withContext(Dispatchers.IO) {
    val expectedCount = if (shape.isEmpty()) 1L else shape.fold(1L) { acc, d -> acc * d }
    require(expectedCount > 0L) { "Tensor shape must have positive element count: $shape" }
    require(values.size.toLong() == expectedCount) {
      "Shape $shape requires $expectedCount elements, got ${values.size} (refusing silent truncation/padding)"
    }
    val rawBytes = NpyCodec.doublesToTypedBytes(values, dtype)
    persistTensorBytes(projectId, name, shape, dtype, rawBytes, source)
  }

  suspend fun createTensorFromRawBytes(
    projectId: String,
    name: String,
    shape: List<Long>,
    dtype: TensorDtype,
    rawLittleEndianBytes: ByteArray,
    source: EventSource = EventSource.UI,
  ): TensorEntity = withContext(Dispatchers.IO) {
    val expectedCount = if (shape.isEmpty()) 1L else shape.fold(1L) { acc, d -> acc * d }
    require(rawLittleEndianBytes.size.toLong() == expectedCount * dtype.byteSize) {
      "Expected ${expectedCount * dtype.byteSize} bytes for shape $shape and $dtype, got ${rawLittleEndianBytes.size}"
    }
    persistTensorBytes(projectId, name, shape, dtype, rawLittleEndianBytes, source)
  }

  suspend fun createInitializedTensor(
    projectId: String,
    name: String,
    shape: List<Long>,
    dtype: TensorDtype,
    mode: String, // zeros, ones, random, normal, range, constant
    seed: Long? = null,
    start: Double = 0.0,
    step: Double = 1.0,
    constantValue: Double = 0.0,
    source: EventSource = EventSource.UI,
  ): TensorEntity = withContext(Dispatchers.IO) {
    val count = (if (shape.isEmpty()) 1L else shape.fold(1L) { acc, d -> acc * d }).toInt()
    require(count in 1..4_000_000) { "Element count out of bounds: $count" }
    val rng = if (seed != null) Random(seed) else Random.Default
    val values = DoubleArray(count) { idx ->
      when (mode.lowercase()) {
        "zeros" -> 0.0
        "ones" -> 1.0
        "constant" -> constantValue
        "range" -> start + idx * step
        "uniform", "random" -> rng.nextDouble(-1.0, 1.0)
        "normal", "randn" -> {
          // Box-Muller transform
          val u1 = rng.nextDouble(1e-9, 1.0)
          val u2 = rng.nextDouble(0.0, 1.0)
          sqrt(-2.0 * kotlin.math.ln(u1)) * kotlin.math.cos(2.0 * Math.PI * u2)
        }
        else -> 0.0
      }
    }
    createTensorFromDoubles(projectId, name, shape, dtype, values, source)
  }

  suspend fun importNpyFile(
    projectId: String,
    npyFile: File,
    name: String? = null,
    source: EventSource = EventSource.UI,
  ): TensorEntity = withContext(Dispatchers.IO) {
    val decoded = NpyCodec.decode(npyFile.readBytes())
    persistTensorBytes(
      projectId = projectId,
      name = name ?: npyFile.nameWithoutExtension,
      shape = decoded.shape,
      dtype = decoded.dtype,
      rawBytes = decoded.rawLittleEndianBytes,
      source = source,
    )
  }

  suspend fun exportNpyToProject(
    tensorId: String,
    projectId: String,
    relativePath: String,
    source: EventSource = EventSource.UI,
  ): String = withContext(Dispatchers.IO) {
    val entity = tensorDao.getById(tensorId) ?: throw IllegalArgumentException("Tensor not found: $tensorId")
    val npyBytes = File(entity.dataFilePath).readBytes()
    val outEntry = filesystemService.writeBytes(projectId, relativePath, npyBytes, source)
    outEntry.relativePath
  }

  suspend fun readTensorAsFloats(tensorId: String): Pair<TensorEntity, FloatArray> = withContext(Dispatchers.IO) {
    val entity = tensorDao.getById(tensorId) ?: throw IllegalArgumentException("Tensor not found: $tensorId")
    val decoded = NpyCodec.decode(File(entity.dataFilePath).readBytes())
    entity to NpyCodec.bytesToFloats(decoded.rawLittleEndianBytes, decoded.dtype)
  }

  suspend fun readTensorSlice(tensorId: String, offset: Int, limit: Int): List<Double> = withContext(Dispatchers.IO) {
    val entity = tensorDao.getById(tensorId) ?: throw IllegalArgumentException("Tensor not found: $tensorId")
    val decoded = NpyCodec.decode(File(entity.dataFilePath).readBytes())
    val all = bytesToDoubles(decoded.rawLittleEndianBytes, decoded.dtype)
    if (offset >= all.size) return@withContext emptyList()
    val end = (offset + limit).coerceAtMost(all.size)
    all.slice(offset until end)
  }

  suspend fun transformTensor(
    tensorId: String,
    operation: String, // reshape, normalize, scale, abs, relu, cast
    newShape: List<Long>? = null,
    scaleFactor: Double = 1.0,
    targetDtype: TensorDtype? = null,
    source: EventSource = EventSource.UI,
  ): TensorEntity = withContext(Dispatchers.IO) {
    val entity = tensorDao.getById(tensorId) ?: throw IllegalArgumentException("Tensor not found: $tensorId")
    val decoded = NpyCodec.decode(File(entity.dataFilePath).readBytes())
    val values = bytesToDoubles(decoded.rawLittleEndianBytes, decoded.dtype)
    val shape = parseShape(entity.shapeJson)
    val finalShape = newShape ?: shape
    val expected = if (finalShape.isEmpty()) 1L else finalShape.fold(1L) { a, b -> a * b }
    require(expected == values.size.toLong()) {
      "Reshape target $finalShape ($expected elements) does not match element count ${values.size}"
    }
    val transformed = when (operation.lowercase()) {
      "reshape" -> values
      "scale" -> DoubleArray(values.size) { values[it] * scaleFactor }
      "abs" -> DoubleArray(values.size) { abs(values[it]) }
      "relu" -> DoubleArray(values.size) { kotlin.math.max(0.0, values[it]) }
      "normalize" -> {
        val mean = values.average()
        val variance = values.fold(0.0) { acc, v -> acc + (v - mean) * (v - mean) } / values.size.coerceAtLeast(1)
        val std = sqrt(variance).takeIf { it > 1e-12 } ?: 1.0
        DoubleArray(values.size) { (values[it] - mean) / std }
      }
      "cast" -> values
      else -> throw IllegalArgumentException("Unsupported tensor transform: $operation")
    }
    createTensorFromDoubles(
      projectId = entity.projectId,
      name = "${entity.name}_${operation.lowercase()}",
      shape = finalShape,
      dtype = targetDtype ?: decoded.dtype,
      values = transformed,
      source = source,
    )
  }

  suspend fun compareTensors(tensorAId: String, tensorBId: String): TensorDiffResult = withContext(Dispatchers.IO) {
    val a = tensorDao.getById(tensorAId) ?: throw IllegalArgumentException("Tensor not found: $tensorAId")
    val b = tensorDao.getById(tensorBId) ?: throw IllegalArgumentException("Tensor not found: $tensorBId")
    val decA = NpyCodec.decode(File(a.dataFilePath).readBytes())
    val decB = NpyCodec.decode(File(b.dataFilePath).readBytes())
    val valsA = bytesToDoubles(decA.rawLittleEndianBytes, decA.dtype)
    val valsB = bytesToDoubles(decB.rawLittleEndianBytes, decB.dtype)
    val count = minOf(valsA.size, valsB.size)
    var maxDiff = 0.0
    var sumAbs = 0.0
    var sumSq = 0.0
    for (i in 0 until count) {
      val d = abs(valsA[i] - valsB[i])
      if (d > maxDiff) maxDiff = d
      sumAbs += d
      sumSq += d * d
    }
    TensorDiffResult(
      tensorAId = tensorAId,
      tensorBId = tensorBId,
      shapeMatch = decA.shape == decB.shape,
      elementCount = count.toLong(),
      maxAbsDiff = maxDiff,
      meanAbsDiff = if (count > 0) sumAbs / count else 0.0,
      rmse = if (count > 0) sqrt(sumSq / count) else 0.0,
    )
  }

  suspend fun getTensor(tensorId: String): TensorEntity? = tensorDao.getById(tensorId)

  suspend fun deleteTensor(tensorId: String) {
    val entity = tensorDao.getById(tensorId) ?: return
    runCatching { File(entity.dataFilePath).delete() }
    tensorDao.deleteById(tensorId)
  }

  fun computeStats(shape: List<Long>, dtype: TensorDtype, rawBytes: ByteArray, bins: Int = 12): TensorStats {
    val values = bytesToDoubles(rawBytes, dtype)
    if (values.isEmpty()) {
      return TensorStats(0L, rawBytes.size.toLong(), 0.0, 0.0, 0.0, 0.0, List(bins) { 0 }, emptyList())
    }
    var minV = Double.POSITIVE_INFINITY
    var maxV = Double.NEGATIVE_INFINITY
    var sum = 0.0
    for (v in values) {
      if (v < minV) minV = v
      if (v > maxV) maxV = v
      sum += v
    }
    val mean = sum / values.size
    var varSum = 0.0
    for (v in values) {
      val diff = v - mean
      varSum += diff * diff
    }
    val std = sqrt(varSum / values.size)
    val hist = IntArray(bins)
    val span = (maxV - minV).takeIf { it > 1e-12 } ?: 1.0
    for (v in values) {
      val b = (((v - minV) / span) * (bins - 1)).toInt().coerceIn(0, bins - 1)
      hist[b]++
    }
    return TensorStats(
      elementCount = values.size.toLong(),
      byteSize = rawBytes.size.toLong(),
      min = minV,
      max = maxV,
      mean = mean,
      stdDev = std,
      histogramBins = hist.toList(),
      previewValues = values.take(64),
    )
  }

  private suspend fun persistTensorBytes(
    projectId: String,
    name: String,
    shape: List<Long>,
    dtype: TensorDtype,
    rawBytes: ByteArray,
    source: EventSource,
  ): TensorEntity {
    val id = IdGenerator.newId("ten")
    val npyBytes = NpyCodec.encode(shape, dtype, rawBytes)
    val npyFile = File(filesystemService.tensorsRoot, "$id.npy")
    npyFile.parentFile?.mkdirs()
    npyFile.writeBytes(npyBytes)

    val stats = computeStats(shape, dtype, rawBytes)
    val previewObj = JSONObject().apply {
      put("values", JSONArray(stats.previewValues))
      put("histogram", JSONArray(stats.histogramBins))
    }
    val entity = TensorEntity(
      id = id,
      projectId = projectId,
      name = name,
      shapeJson = JSONArray(shape).toString(),
      dtype = dtype.wireName,
      elementCount = stats.elementCount,
      byteSize = stats.byteSize,
      dataFilePath = npyFile.absolutePath,
      minVal = stats.min,
      maxVal = stats.max,
      meanVal = stats.mean,
      stdVal = stats.stdDev,
      previewJson = previewObj.toString(),
      createdAtMs = System.currentTimeMillis(),
      lastModifiedBy = source.wireName,
      revision = 1L,
    )
    tensorDao.upsert(entity)
    eventBus.emit(
      type = EventType.TENSOR_CREATED,
      source = source,
      summary = "Created tensor '$name' ${shape} (${dtype.wireName})",
      projectId = projectId,
      resourceId = id,
      revision = 1L,
    )
    return entity
  }

  fun parseShape(shapeJson: String): List<Long> {
    val arr = JSONArray(shapeJson)
    return List(arr.length()) { arr.getLong(it) }
  }

  fun bytesToDoubles(bytes: ByteArray, dtype: TensorDtype): DoubleArray {
    val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    return when (dtype) {
      TensorDtype.FLOAT32 -> DoubleArray(bytes.size / 4) { bb.float.toDouble() }
      TensorDtype.FLOAT64 -> DoubleArray(bytes.size / 8) { bb.double }
      TensorDtype.INT32 -> DoubleArray(bytes.size / 4) { bb.int.toDouble() }
      TensorDtype.INT64 -> DoubleArray(bytes.size / 8) { bb.long.toDouble() }
      TensorDtype.INT16 -> DoubleArray(bytes.size / 2) { bb.short.toDouble() }
      TensorDtype.INT8 -> DoubleArray(bytes.size) { bytes[it].toDouble() }
      TensorDtype.UINT8 -> DoubleArray(bytes.size) { (bytes[it].toInt() and 0xFF).toDouble() }
      TensorDtype.BOOL -> DoubleArray(bytes.size) { if (bytes[it].toInt() != 0) 1.0 else 0.0 }
    }
  }
}
