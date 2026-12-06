package com.example.execlab.feature.datasets

import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import com.example.execlab.core.database.DatasetDao
import com.example.execlab.core.database.DatasetEntity
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.filesystem.FilesystemService
import com.example.execlab.model.tensor.NpyCodec
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.zip.ZipInputStream
import kotlin.random.Random

data class DatasetColumnMeta(
  val name: String,
  val dtype: String,
  val role: String = "feature", // feature | label | ignored
  val sample: String = "",
)

data class DatasetPreview(
  val datasetId: String,
  val datasetName: String,
  val format: String,
  val headers: List<String>,
  val rows: List<List<String>>,
  val totalRows: Long,
  val filteredRows: Long,
  val offset: Int = 0,
  val columns: List<DatasetColumnMeta> = emptyList(),
  val editable: Boolean = false,
)

class DatasetService(
  private val datasetDao: DatasetDao,
  private val filesystemService: FilesystemService,
  private val eventBus: ApplicationEventBus,
) {
  suspend fun importDataset(
    projectId: String,
    sourceFile: File,
    name: String? = null,
    source: EventSource = EventSource.UI,
  ): DatasetEntity = withContext(Dispatchers.IO) {
    require(sourceFile.exists() && sourceFile.isFile) { "Dataset file not found: ${sourceFile.absolutePath}" }
    val id = IdGenerator.newId("dst")
    val ext = sourceFile.extension.lowercase().ifEmpty { "csv" }
    val destFile = File(filesystemService.datasetsRoot, "$id.$ext")
    sourceFile.copyTo(destFile, overwrite = true)

    val (rowCount, colCount, schemaJson, summaryJson) = analyzeDatasetFile(destFile, ext)
    val now = System.currentTimeMillis()
    val entity = DatasetEntity(
      id = id,
      projectId = projectId,
      name = name?.trim()?.ifEmpty { null } ?: sourceFile.nameWithoutExtension,
      format = ext,
      filePath = destFile.absolutePath,
      rowCount = rowCount,
      columnCount = colCount,
      schemaJson = schemaJson,
      summaryJson = summaryJson,
      createdAtMs = now,
      updatedAtMs = now,
      lastModifiedBy = source.wireName,
      revision = 1L,
    )
    datasetDao.upsert(entity)
    saveSnapshotCopy(entity, destFile, "Initial import")
    eventBus.emit(
      type = EventType.DATASET_IMPORTED,
      source = source,
      summary = "Imported dataset '${entity.name}' ($rowCount rows, $ext)",
      projectId = projectId,
      resourceId = id,
      revision = 1L,
    )
    entity
  }

  suspend fun createCsvDatasetFromRows(
    projectId: String,
    name: String,
    headers: List<String>,
    rows: List<List<String>>,
    source: EventSource = EventSource.UI,
  ): DatasetEntity = createDatasetFromSpec(projectId, name, "csv", headers, rows, source)

  suspend fun createDatasetFromSpec(
    projectId: String,
    name: String,
    format: String, // csv | jsonl | json | txt
    headers: List<String>,
    rows: List<List<String>>,
    source: EventSource = EventSource.UI,
  ): DatasetEntity = withContext(Dispatchers.IO) {
    val cleanFmt = format.lowercase().trim().ifEmpty { "csv" }
    val safeName = name.trim().ifEmpty { "dataset_${System.currentTimeMillis()}" }
    val tmp = File(filesystemService.tempRoot, "${safeName.replace(Regex("[^a-zA-Z0-9_]"), "_")}.$cleanFmt")
    writeStructuredContent(tmp, cleanFmt, headers, rows)
    importDataset(projectId, tmp, safeName, source)
  }

  suspend fun previewDataset(
    datasetId: String,
    offset: Int = 0,
    limit: Int = 50,
    searchQuery: String = "",
  ): DatasetPreview = withContext(Dispatchers.IO) {
    val entity = datasetDao.getById(datasetId) ?: throw IllegalArgumentException("Dataset not found: $datasetId")
    val file = File(entity.filePath)
    val columnsMeta = parseColumnMeta(entity.summaryJson)
    val q = searchQuery.trim().lowercase()

    fun filterRows(all: List<List<String>>): List<List<String>> =
      if (q.isEmpty()) all else all.filter { row -> row.any { cell -> cell.lowercase().contains(q) } }

    when (entity.format.lowercase()) {
      "csv" -> {
        val lines = file.readLines().filter { it.isNotBlank() }
        val headers = lines.firstOrNull()?.let { parseCsvLine(it) } ?: emptyList()
        val allRows = lines.drop(1).map { parseCsvLine(it) }
        val filtered = filterRows(allRows)
        val slice = filtered.drop(offset.coerceAtLeast(0)).take(limit.coerceAtLeast(1))
        DatasetPreview(
          datasetId = datasetId,
          datasetName = entity.name,
          format = entity.format,
          headers = headers,
          rows = slice,
          totalRows = allRows.size.toLong(),
          filteredRows = filtered.size.toLong(),
          offset = offset.coerceAtLeast(0),
          columns = columnsMeta,
          editable = true,
        )
      }
      "json" -> {
        val text = file.readText().trim()
        val arr = if (text.startsWith("[")) JSONArray(text) else JSONArray().put(JSONObject(text))
        val keys = if (arr.length() > 0 && arr.optJSONObject(0) != null) {
          arr.getJSONObject(0).keys().asSequence().toList()
        } else listOf("value")
        val allRows = (0 until arr.length()).map { i ->
          val obj = arr.optJSONObject(i)
          if (obj != null) keys.map { k -> obj.opt(k)?.toString() ?: "" }
          else listOf(arr.opt(i)?.toString() ?: "")
        }
        val filtered = filterRows(allRows)
        val slice = filtered.drop(offset.coerceAtLeast(0)).take(limit.coerceAtLeast(1))
        DatasetPreview(
          datasetId = datasetId,
          datasetName = entity.name,
          format = entity.format,
          headers = keys,
          rows = slice,
          totalRows = allRows.size.toLong(),
          filteredRows = filtered.size.toLong(),
          offset = offset.coerceAtLeast(0),
          columns = columnsMeta,
          editable = true,
        )
      }
      "jsonl" -> {
        val lines = file.readLines().filter { it.isNotBlank() }
        val objects = lines.map { runCatching { JSONObject(it) }.getOrNull() }
        val keys = objects.firstOrNull { it != null }?.keys()?.asSequence()?.toList() ?: listOf("text")
        val allRows = lines.mapIndexed { idx, raw ->
          val obj = objects[idx]
          if (obj != null) keys.map { k -> obj.opt(k)?.toString() ?: "" } else listOf(raw)
        }
        val filtered = filterRows(allRows)
        val slice = filtered.drop(offset.coerceAtLeast(0)).take(limit.coerceAtLeast(1))
        DatasetPreview(
          datasetId = datasetId,
          datasetName = entity.name,
          format = entity.format,
          headers = keys,
          rows = slice,
          totalRows = allRows.size.toLong(),
          filteredRows = filtered.size.toLong(),
          offset = offset.coerceAtLeast(0),
          columns = columnsMeta,
          editable = true,
        )
      }
      "txt" -> {
        val allRows = file.readLines().filter { it.isNotBlank() }.map { listOf(it) }
        val filtered = filterRows(allRows)
        val slice = filtered.drop(offset.coerceAtLeast(0)).take(limit.coerceAtLeast(1))
        DatasetPreview(
          datasetId = datasetId,
          datasetName = entity.name,
          format = entity.format,
          headers = listOf("text"),
          rows = slice,
          totalRows = allRows.size.toLong(),
          filteredRows = filtered.size.toLong(),
          offset = offset.coerceAtLeast(0),
          columns = columnsMeta,
          editable = true,
        )
      }
      "npy" -> {
        val npy = NpyCodec.decode(file.readBytes())
        val floats = NpyCodec.bytesToFloats(npy.rawLittleEndianBytes, npy.dtype)
        val cols = npy.shape.lastOrNull()?.toInt()?.coerceIn(1, 16) ?: 1
        val allRows = floats.toList().chunked(cols).map { r -> r.map { "%.4f".format(it) } }
        val filtered = filterRows(allRows)
        val slice = filtered.drop(offset.coerceAtLeast(0)).take(limit.coerceAtLeast(1))
        val headers = List(cols) { "c$it" }
        DatasetPreview(
          datasetId = datasetId,
          datasetName = entity.name,
          format = entity.format,
          headers = headers,
          rows = slice,
          totalRows = allRows.size.toLong(),
          filteredRows = filtered.size.toLong(),
          offset = offset.coerceAtLeast(0),
          columns = columnsMeta,
          editable = false,
        )
      }
      else -> {
        val allRows = file.readLines().map { listOf(it) }
        val filtered = filterRows(allRows)
        val slice = filtered.drop(offset.coerceAtLeast(0)).take(limit.coerceAtLeast(1))
        DatasetPreview(
          datasetId = datasetId,
          datasetName = entity.name,
          format = entity.format,
          headers = listOf("line"),
          rows = slice,
          totalRows = allRows.size.toLong(),
          filteredRows = filtered.size.toLong(),
          offset = offset.coerceAtLeast(0),
          columns = columnsMeta,
          editable = false,
        )
      }
    }
  }

  suspend fun updateDatasetRows(
    datasetId: String,
    headers: List<String>,
    rows: List<List<String>>,
    source: EventSource = EventSource.UI,
  ): DatasetEntity = withContext(Dispatchers.IO) {
    val entity = datasetDao.getById(datasetId) ?: throw IllegalArgumentException("Dataset not found: $datasetId")
    val fmt = entity.format.lowercase()
    require(fmt in setOf("csv", "json", "jsonl", "txt")) { "Inline editing is not supported for binary format '$fmt'" }
    val file = File(entity.filePath)
    writeStructuredContent(file, fmt, headers, rows)

    val (rowCount, colCount, schemaJson, freshSummary) = analyzeDatasetFile(file, fmt, existingSummaryJson = entity.summaryJson)
    val nextRev = entity.revision + 1L
    val updated = entity.copy(
      rowCount = rowCount,
      columnCount = colCount,
      schemaJson = schemaJson,
      summaryJson = freshSummary,
      updatedAtMs = System.currentTimeMillis(),
      lastModifiedBy = source.wireName,
      revision = nextRev,
    )
    datasetDao.upsert(updated)
    saveSnapshotCopy(updated, file, "Row edit rev $nextRev")
    eventBus.emit(
      type = EventType.DATASET_UPDATED,
      source = source,
      summary = "Updated dataset '${updated.name}' (rev $nextRev, $rowCount rows)",
      projectId = updated.projectId,
      resourceId = updated.id,
      revision = nextRev,
    )
    updated
  }

  suspend fun updateColumnConfig(
    datasetId: String,
    featureColumns: List<String>,
    labelColumn: String?,
    source: EventSource = EventSource.UI,
  ): DatasetEntity = withContext(Dispatchers.IO) {
    val entity = datasetDao.getById(datasetId) ?: throw IllegalArgumentException("Dataset not found: $datasetId")
    val summaryObj = runCatching { JSONObject(entity.summaryJson) }.getOrElse { JSONObject() }
    summaryObj.put("feature_columns", JSONArray(featureColumns))
    summaryObj.put("label_column", labelColumn ?: JSONObject.NULL)
    val colsArr = summaryObj.optJSONArray("columns") ?: JSONArray()
    for (i in 0 until colsArr.length()) {
      val col = colsArr.getJSONObject(i)
      val colName = col.optString("name")
      val role = when {
        labelColumn != null && colName == labelColumn -> "label"
        featureColumns.contains(colName) -> "feature"
        else -> "ignored"
      }
      col.put("role", role)
    }
    summaryObj.put("columns", colsArr)

    val nextRev = entity.revision + 1L
    val updated = entity.copy(
      summaryJson = summaryObj.toString(),
      updatedAtMs = System.currentTimeMillis(),
      lastModifiedBy = source.wireName,
      revision = nextRev,
    )
    datasetDao.upsert(updated)
    eventBus.emit(
      type = EventType.DATASET_UPDATED,
      source = source,
      summary = "Updated schema roles on '${updated.name}' (label=${labelColumn ?: "none"})",
      projectId = updated.projectId,
      resourceId = updated.id,
      revision = nextRev,
    )
    updated
  }

  suspend fun transformDataset(
    datasetId: String,
    operation: String, // shuffle, head, reverse, sample
    param: Int = 100,
    source: EventSource = EventSource.UI,
  ): DatasetEntity = withContext(Dispatchers.IO) {
    val entity = datasetDao.getById(datasetId) ?: throw IllegalArgumentException("Dataset not found: $datasetId")
    val fmt = entity.format.lowercase()
    require(fmt in setOf("csv", "jsonl", "txt")) { "Built-in transform supports CSV/JSONL/TXT; use Python for $fmt" }
    val preview = previewDataset(datasetId, offset = 0, limit = Int.MAX_VALUE)
    val transformedRows = when (operation.lowercase()) {
      "shuffle" -> preview.rows.shuffled()
      "head" -> preview.rows.take(param.coerceAtLeast(1))
      "reverse" -> preview.rows.reversed()
      "sample" -> {
        val k = param.coerceIn(1, preview.rows.size.coerceAtLeast(1))
        preview.rows.shuffled(Random(42)).take(k)
      }
      else -> preview.rows
    }
    createDatasetFromSpec(
      projectId = entity.projectId,
      name = "${entity.name}_${operation.lowercase()}",
      format = fmt,
      headers = preview.headers,
      rows = transformedRows,
      source = source,
    )
  }

  suspend fun splitDataset(
    datasetId: String,
    trainRatio: Double = 0.8,
    valRatio: Double = 0.1,
    source: EventSource = EventSource.UI,
  ): List<DatasetEntity> = withContext(Dispatchers.IO) {
    val entity = datasetDao.getById(datasetId) ?: throw IllegalArgumentException("Dataset not found: $datasetId")
    val fmt = entity.format.lowercase()
    require(fmt in setOf("csv", "jsonl", "txt")) { "Built-in split requires CSV, JSONL, or TXT format" }
    val preview = previewDataset(datasetId, offset = 0, limit = Int.MAX_VALUE)
    val body = preview.rows
    val trainEnd = (body.size * trainRatio).toInt().coerceIn(0, body.size)
    val valEnd = (trainEnd + (body.size * valRatio).toInt()).coerceIn(trainEnd, body.size)

    val splits = listOf(
      "train" to body.subList(0, trainEnd),
      "val" to body.subList(trainEnd, valEnd),
      "test" to body.subList(valEnd, body.size),
    )
    splits.map { (suffix, rows) ->
      createDatasetFromSpec(
        projectId = entity.projectId,
        name = "${entity.name}_$suffix",
        format = fmt,
        headers = preview.headers,
        rows = rows,
        source = source,
      )
    }
  }

  suspend fun exportToProject(datasetId: String, relativePath: String, source: EventSource = EventSource.UI): String =
    withContext(Dispatchers.IO) {
      val entity = datasetDao.getById(datasetId) ?: throw IllegalArgumentException("Dataset not found: $datasetId")
      val bytes = File(entity.filePath).readBytes()
      filesystemService.writeBytes(entity.projectId, relativePath, bytes, source).relativePath
    }

  suspend fun deleteDataset(datasetId: String, source: EventSource = EventSource.UI): Boolean = withContext(Dispatchers.IO) {
    val entity = datasetDao.getById(datasetId) ?: return@withContext false
    runCatching { File(entity.filePath).delete() }
    datasetDao.deleteById(datasetId)
    eventBus.emit(
      type = EventType.DATASET_UPDATED,
      source = source,
      summary = "Deleted dataset '${entity.name}'",
      projectId = entity.projectId,
      resourceId = entity.id,
    )
    true
  }

  suspend fun getDataset(datasetId: String): DatasetEntity? = datasetDao.getById(datasetId)

  private fun saveSnapshotCopy(entity: DatasetEntity, file: File, note: String) {
    runCatching {
      val dir = File(filesystemService.datasetsRoot, "snapshots/${entity.id}").apply { mkdirs() }
      val snapFile = File(dir, "rev_${entity.revision}.${entity.format}")
      file.copyTo(snapFile, overwrite = true)
      val metaFile = File(dir, "rev_${entity.revision}.meta.json")
      metaFile.writeText(
        JSONObject()
          .put("revision", entity.revision)
          .put("rows", entity.rowCount)
          .put("columns", entity.columnCount)
          .put("note", note)
          .put("timestamp_ms", System.currentTimeMillis())
          .toString()
      )
    }
  }

  private fun writeStructuredContent(
    targetFile: File,
    format: String,
    headers: List<String>,
    rows: List<List<String>>,
  ) {
    val effectiveHeaders = headers.ifEmpty { listOf("value") }
    when (format.lowercase()) {
      "csv" -> {
        val sb = StringBuilder()
        sb.appendLine(effectiveHeaders.joinToString(",") { escapeCsvCell(it) })
        rows.forEach { row ->
          val padded = List(effectiveHeaders.size) { idx -> escapeCsvCell(row.getOrElse(idx) { "" }) }
          sb.appendLine(padded.joinToString(","))
        }
        targetFile.writeText(sb.toString())
      }
      "jsonl" -> {
        val sb = StringBuilder()
        rows.forEach { row ->
          val obj = JSONObject()
          effectiveHeaders.forEachIndexed { idx, h ->
            obj.put(h, parseTypedJsonScalar(row.getOrElse(idx) { "" }))
          }
          sb.appendLine(obj.toString())
        }
        targetFile.writeText(sb.toString())
      }
      "json" -> {
        val arr = JSONArray()
        rows.forEach { row ->
          val obj = JSONObject()
          effectiveHeaders.forEachIndexed { idx, h ->
            obj.put(h, parseTypedJsonScalar(row.getOrElse(idx) { "" }))
          }
          arr.put(obj)
        }
        targetFile.writeText(arr.toString(2))
      }
      "txt" -> {
        targetFile.writeText(rows.joinToString("\n") { it.firstOrNull().orEmpty() })
      }
      else -> {
        targetFile.writeText(rows.joinToString("\n") { it.joinToString(",") })
      }
    }
  }

  private fun analyzeDatasetFile(
    file: File,
    ext: String,
    existingSummaryJson: String? = null,
  ): Tuple4 {
    val existingSummary = existingSummaryJson?.let { runCatching { JSONObject(it) }.getOrNull() }
    val prevFeatures = existingSummary?.optJSONArray("feature_columns")?.let { a ->
      List(a.length()) { a.optString(it) }
    }
    val prevLabel = existingSummary?.optString("label_column")?.takeIf { it.isNotBlank() && it != "null" }

    return when (ext) {
      "csv" -> {
        val lines = file.readLines().filter { it.isNotBlank() }
        val headers = lines.firstOrNull()?.let { parseCsvLine(it) } ?: emptyList()
        val parsedRows = lines.drop(1).map { parseCsvLine(it) }
        buildTabularAnalysis("csv", headers, parsedRows, prevFeatures, prevLabel)
      }
      "jsonl" -> {
        val lines = file.readLines().filter { it.isNotBlank() }
        val objects = lines.map { runCatching { JSONObject(it) }.getOrNull() }
        val headers = objects.firstOrNull { it != null }?.keys()?.asSequence()?.toList() ?: listOf("text")
        val parsedRows = lines.mapIndexed { idx, raw ->
          val obj = objects[idx]
          if (obj != null) headers.map { k -> obj.opt(k)?.toString() ?: "" } else listOf(raw)
        }
        buildTabularAnalysis("jsonl", headers, parsedRows, prevFeatures, prevLabel)
      }
      "json" -> {
        val text = file.readText().trim()
        val arr = if (text.startsWith("[")) JSONArray(text) else JSONArray().put(JSONObject(text))
        val keys = if (arr.length() > 0 && arr.optJSONObject(0) != null) {
          arr.getJSONObject(0).keys().asSequence().toList()
        } else listOf("value")
        val parsedRows = (0 until arr.length()).map { i ->
          val obj = arr.optJSONObject(i)
          if (obj != null) keys.map { k -> obj.opt(k)?.toString() ?: "" } else listOf(arr.opt(i)?.toString() ?: "")
        }
        buildTabularAnalysis("json", keys, parsedRows, prevFeatures, prevLabel)
      }
      "txt" -> {
        val lines = file.readLines().filter { it.isNotBlank() }
        val headers = listOf("text")
        buildTabularAnalysis("txt", headers, lines.map { listOf(it) }, prevFeatures, prevLabel)
      }
      "npy" -> {
        val npy = NpyCodec.decode(file.readBytes())
        val rows = npy.shape.firstOrNull() ?: 1L
        val cols = if (npy.shape.size > 1) npy.shape[1].toInt() else 1
        Tuple4(
          rows,
          cols,
          JSONArray(npy.shape).toString(),
          JSONObject().put("format", "npy").put("dtype", npy.dtype.wireName).put("shape", JSONArray(npy.shape)).toString(),
        )
      }
      "npz" -> {
        val entries = mutableListOf<String>()
        ZipInputStream(file.inputStream()).use { zis ->
          var e = zis.nextEntry
          while (e != null) {
            entries.add(e.name)
            e = zis.nextEntry
          }
        }
        Tuple4(
          entries.size.toLong(),
          1,
          JSONArray(entries).toString(),
          JSONObject().put("format", "npz").put("arrays", JSONArray(entries)).toString(),
        )
      }
      else -> {
        val lines = file.readLines()
        Tuple4(lines.size.toLong(), 1, "[]", JSONObject().put("format", ext).put("sizeBytes", file.length()).toString())
      }
    }
  }

  private fun buildTabularAnalysis(
    format: String,
    headers: List<String>,
    rows: List<List<String>>,
    prevFeatures: List<String>?,
    prevLabel: String?,
  ): Tuple4 {
    val labelCol = prevLabel?.takeIf { headers.contains(it) }
      ?: headers.firstOrNull { it.equals("label", true) || it.equals("target", true) || it.equals("y", true) }
      ?: if (headers.size > 1) headers.last() else null
    val featureCols = prevFeatures?.filter { headers.contains(it) && it != labelCol }?.ifEmpty { null }
      ?: headers.filter { it != labelCol }

    val colsArr = JSONArray()
    headers.forEachIndexed { idx, name ->
      val samples = rows.take(25).mapNotNull { r -> r.getOrNull(idx)?.takeIf { it.isNotBlank() } }
      val dtype = inferColumnDtype(samples)
      val role = when {
        name == labelCol -> "label"
        featureCols.contains(name) -> "feature"
        else -> "ignored"
      }
      colsArr.put(
        JSONObject()
          .put("name", name)
          .put("dtype", dtype)
          .put("role", role)
          .put("sample", samples.firstOrNull() ?: "")
      )
    }

    val summary = JSONObject()
      .put("format", format)
      .put("columns_count", headers.size)
      .put("rows", rows.size.toLong())
      .put("columns", colsArr)
      .put("feature_columns", JSONArray(featureCols))
      .put("label_column", labelCol ?: JSONObject.NULL)
      .toString()

    return Tuple4(rows.size.toLong(), headers.size, JSONArray(headers).toString(), summary)
  }

  private fun inferColumnDtype(samples: List<String>): String {
    if (samples.isEmpty()) return "string"
    if (samples.all { it.equals("true", true) || it.equals("false", true) }) return "bool"
    if (samples.all { it.toLongOrNull() != null }) return "int"
    if (samples.all { it.toDoubleOrNull() != null }) return "float"
    return "string"
  }

  private fun parseColumnMeta(summaryJson: String): List<DatasetColumnMeta> {
    val obj = runCatching { JSONObject(summaryJson) }.getOrNull() ?: return emptyList()
    val arr = obj.optJSONArray("columns") ?: return emptyList()
    return List(arr.length()) { i ->
      val c = arr.getJSONObject(i)
      DatasetColumnMeta(
        name = c.optString("name"),
        dtype = c.optString("dtype", "string"),
        role = c.optString("role", "feature"),
        sample = c.optString("sample", ""),
      )
    }
  }

  private fun parseCsvLine(line: String): List<String> {
    val result = mutableListOf<String>()
    val cur = StringBuilder()
    var inQuotes = false
    var i = 0
    while (i < line.length) {
      val ch = line[i]
      when {
        ch == '"' -> {
          if (inQuotes && i + 1 < line.length && line[i + 1] == '"') {
            cur.append('"')
            i++
          } else {
            inQuotes = !inQuotes
          }
        }
        ch == ',' && !inQuotes -> {
          result.add(cur.toString().trim())
          cur.clear()
        }
        else -> cur.append(ch)
      }
      i++
    }
    result.add(cur.toString().trim())
    return result
  }

  private fun escapeCsvCell(value: String): String {
    return if (value.contains(',') || value.contains('"') || value.contains('\n')) {
      "\"${value.replace("\"", "\"\"")}\""
    } else value
  }

  private fun parseTypedJsonScalar(raw: String): Any {
    val t = raw.trim()
    t.toLongOrNull()?.let { return it }
    t.toDoubleOrNull()?.let { return it }
    if (t.equals("true", ignoreCase = true)) return true
    if (t.equals("false", ignoreCase = true)) return false
    return raw
  }

  private data class Tuple4(val rows: Long, val cols: Int, val schemaJson: String, val summaryJson: String)
}
