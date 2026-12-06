package com.example.execlab.model.registry

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import com.example.execlab.core.common.TensorDtype
import com.example.execlab.model.tensor.NpyCodec
import com.example.execlab.multimodal.MultimodalFeatureExtractor
import com.example.execlab.runtime.RuntimeInputSpec
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp

enum class InputRole(val wireName: String, val label: String) {
  TENSOR("tensor", "Tensor / Vector"),
  TEXT("text", "Text / Prompt"),
  IMAGE("image", "Image (Photo Picker)"),
  SCALAR("scalar", "Scalar Parameter"),
  ARRAY("array", "Table / Numeric Array"),
  FILE("file", "Workspace / Binary File");

  companion object {
    fun fromWire(value: String?): InputRole =
      entries.firstOrNull { it.wireName.equals(value, ignoreCase = true) } ?: TENSOR
  }
}

enum class ModelCategory(val wireName: String, val label: String) {
  GENERAL("general", "General"),
  CLASSIFIER("classifier", "Classifier"),
  REGRESSOR("regressor", "Regressor"),
  EMBEDDING("embedding", "Embedding"),
  VISION("vision", "Vision"),
  GENERATIVE("generative", "Generative"),
  MULTI_IO("multi_io", "Multi-I/O");

  companion object {
    fun fromWire(value: String?): ModelCategory =
      entries.firstOrNull { it.wireName.equals(value, ignoreCase = true) } ?: GENERAL
  }
}

data class ModelInputFieldSchema(
  val name: String,
  val role: InputRole = InputRole.TENSOR,
  val dtype: TensorDtype = TensorDtype.FLOAT32,
  val shape: List<Long> = listOf(1L, 4L),
  val dynamic: Boolean = false,
  val preprocessing: String = "none", // none | zero_one | neg_one_one | imagenet | ascii_tokens | hash_tokens | string_evalue
  val description: String = "",
)

data class ModelOutputFieldSchema(
  val name: String,
  val role: String = "tensor", // tensor | logits | probabilities | embedding | text | scalar
  val dtype: TensorDtype = TensorDtype.FLOAT32,
  val shape: List<Long> = listOf(1L, 4L),
  val labels: List<String> = emptyList(),
)

data class ModelSchemaMetadata(
  val schemaSource: String = "inferred",
  val category: ModelCategory = ModelCategory.GENERAL,
  val note: String = "Burn/ExecuLab model artifact schema.",
)

object ModelSchemaCodec {
  fun parseInputSchemas(json: String): List<ModelInputFieldSchema> = runCatching {
    val arr = JSONArray(json)
    List(arr.length()) { i ->
      val o = arr.getJSONObject(i)
      val shapeArr = o.optJSONArray("shape") ?: JSONArray().put(1).put(4)
      ModelInputFieldSchema(
        name = o.optString("name", "input_$i"),
        role = InputRole.fromWire(o.optString("role", "tensor")),
        dtype = TensorDtype.fromWire(o.optString("dtype", "float32")),
        shape = List(shapeArr.length()) { j -> shapeArr.optLong(j, 1L) }.ifEmpty { listOf(1L, 4L) },
        dynamic = o.optBoolean("dynamic", false),
        preprocessing = o.optString("preprocessing", "none"),
        description = o.optString("description", ""),
      )
    }
  }.getOrDefault(listOf(ModelInputFieldSchema("input_0")))

  fun encodeInputSchemas(list: List<ModelInputFieldSchema>): String {
    val arr = JSONArray()
    list.forEach { f ->
      arr.put(JSONObject().apply {
        put("name", f.name)
        put("role", f.role.wireName)
        put("dtype", f.dtype.wireName)
        put("shape", JSONArray(f.shape))
        put("dynamic", f.dynamic)
        put("preprocessing", f.preprocessing)
        put("description", f.description)
      })
    }
    return arr.toString()
  }

  fun parseOutputSchemas(json: String): List<ModelOutputFieldSchema> = runCatching {
    val arr = JSONArray(json)
    List(arr.length()) { i ->
      val o = arr.getJSONObject(i)
      val shapeArr = o.optJSONArray("shape") ?: JSONArray().put(1).put(4)
      val lblArr = o.optJSONArray("labels") ?: JSONArray()
      ModelOutputFieldSchema(
        name = o.optString("name", "output_$i"),
        role = o.optString("role", "tensor"),
        dtype = TensorDtype.fromWire(o.optString("dtype", "float32")),
        shape = List(shapeArr.length()) { j -> shapeArr.optLong(j, 1L) },
        labels = List(lblArr.length()) { j -> lblArr.optString(j) },
      )
    }
  }.getOrDefault(listOf(ModelOutputFieldSchema("output_0")))

  fun encodeOutputSchemas(list: List<ModelOutputFieldSchema>): String {
    val arr = JSONArray()
    list.forEach { f ->
      arr.put(JSONObject().apply {
        put("name", f.name)
        put("role", f.role)
        put("dtype", f.dtype.wireName)
        put("shape", JSONArray(f.shape))
        put("labels", JSONArray(f.labels))
      })
    }
    return arr.toString()
  }

  fun parseExportMeta(json: String): ModelSchemaMetadata = runCatching {
    val o = JSONObject(json)
    ModelSchemaMetadata(
      schemaSource = o.optString("schemaSource", "inferred"),
      category = ModelCategory.fromWire(o.optString("category", "general")),
      note = o.optString("schemaNote", o.optString("validationNote", "")),
    )
  }.getOrDefault(ModelSchemaMetadata())

  fun buildPresetSchemas(category: ModelCategory): Pair<List<ModelInputFieldSchema>, List<ModelOutputFieldSchema>> {
    return when (category) {
      ModelCategory.VISION -> listOf(
        ModelInputFieldSchema(
          name = "image_features",
          role = InputRole.IMAGE,
          dtype = TensorDtype.FLOAT32,
          shape = listOf(1L, 16L),
          dynamic = true,
          preprocessing = "zero_one",
          description = "Image feature vector (or NCHW image tensor)",
        )
      ) to listOf(
        ModelOutputFieldSchema(
          name = "logits",
          role = "probabilities",
          dtype = TensorDtype.FLOAT32,
          shape = listOf(1L, 4L),
        )
      )
      ModelCategory.GENERATIVE -> listOf(
        ModelInputFieldSchema(
          name = "text_features",
          role = InputRole.TEXT,
          dtype = TensorDtype.FLOAT32,
          shape = listOf(1L, 16L),
          dynamic = true,
          preprocessing = "hash_tokens",
          description = "Tokenized / hashed text feature sequence",
        )
      ) to listOf(
        ModelOutputFieldSchema(name = "logits", role = "logits", dtype = TensorDtype.FLOAT32, shape = listOf(1L, 16L))
      )
      ModelCategory.CLASSIFIER -> listOf(
        ModelInputFieldSchema(
          name = "features",
          role = InputRole.ARRAY,
          dtype = TensorDtype.FLOAT32,
          shape = listOf(1L, 4L),
          dynamic = true,
          preprocessing = "none",
          description = "Numeric or multimodal feature vector",
        )
      ) to listOf(
        ModelOutputFieldSchema(name = "class_logits", role = "probabilities", dtype = TensorDtype.FLOAT32, shape = listOf(1L, 3L), labels = listOf("class_0", "class_1", "class_2"))
      )
      ModelCategory.EMBEDDING -> listOf(
        ModelInputFieldSchema(
          name = "text_input",
          role = InputRole.TEXT,
          dtype = TensorDtype.FLOAT32,
          shape = listOf(1L, 32L),
          dynamic = true,
          preprocessing = "hash_tokens",
          description = "Hashed n-gram text embedding input",
        )
      ) to listOf(
        ModelOutputFieldSchema(name = "embedding", role = "embedding", dtype = TensorDtype.FLOAT32, shape = listOf(1L, 32L))
      )
      ModelCategory.REGRESSOR -> listOf(
        ModelInputFieldSchema(
          name = "features",
          role = InputRole.ARRAY,
          dtype = TensorDtype.FLOAT32,
          shape = listOf(1L, 8L),
          dynamic = true,
          preprocessing = "none",
        )
      ) to listOf(
        ModelOutputFieldSchema(name = "prediction", role = "scalar", dtype = TensorDtype.FLOAT32, shape = listOf(1L, 1L))
      )
      ModelCategory.MULTI_IO -> listOf(
        ModelInputFieldSchema("features", InputRole.ARRAY, TensorDtype.FLOAT32, listOf(1L, 4L), dynamic = true),
        ModelInputFieldSchema("scale", InputRole.SCALAR, TensorDtype.FLOAT64, emptyList(), dynamic = false),
      ) to listOf(
        ModelOutputFieldSchema("output_0", "tensor", TensorDtype.FLOAT32, listOf(1L, 4L)),
      )
      ModelCategory.GENERAL -> listOf(
        ModelInputFieldSchema("input_0", InputRole.TENSOR, TensorDtype.FLOAT32, listOf(1L, 4L), dynamic = true)
      ) to listOf(
        ModelOutputFieldSchema("output_0", "tensor", TensorDtype.FLOAT32, listOf(1L, 4L))
      )
    }
  }
}

object InputPreprocessor {
  fun buildTextSpec(schema: ModelInputFieldSchema, text: String): RuntimeInputSpec {
    if (schema.preprocessing == "string_evalue") {
      return RuntimeInputSpec(
        name = schema.name,
        dtype = TensorDtype.UINT8,
        shape = emptyList(),
        scalarString = text,
      )
    }
    val featDim = (schema.shape.lastOrNull()?.toInt() ?: 16).coerceIn(1, 512)
    val batch = (schema.shape.firstOrNull()?.toInt() ?: 1).coerceIn(1, 16)
    val floats = if (schema.dtype == TensorDtype.FLOAT32) {
      val vec = MultimodalFeatureExtractor.extractTextFeatures(text, featDim)
      FloatArray(batch * featDim) { idx -> vec[idx % featDim] }
    } else {
      null
    }
    if (floats != null) {
      return RuntimeInputSpec(
        name = schema.name,
        dtype = TensorDtype.FLOAT32,
        shape = listOf(batch.toLong(), featDim.toLong()),
        rawLittleEndianBytes = NpyCodec.floatsToBytes(floats),
      )
    }

    val total = batch * featDim
    val ids = LongArray(total)
    val tokens = if (schema.preprocessing == "hash_tokens") {
      text.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }.map { (it.hashCode() and 0x7FFF).toLong() }
    } else {
      text.toByteArray(Charsets.UTF_8).map { (it.toInt() and 0xFF).toLong() }
    }
    for (i in 0 until minOf(featDim, tokens.size)) {
      ids[i] = tokens[i]
    }
    return when (schema.dtype) {
      TensorDtype.INT32 -> {
        val bb = ByteBuffer.allocate(total * 4).order(ByteOrder.LITTLE_ENDIAN)
        ids.forEach { bb.putInt(it.toInt()) }
        RuntimeInputSpec(schema.name, TensorDtype.INT32, listOf(batch.toLong(), featDim.toLong()), rawLittleEndianBytes = bb.array())
      }
      else -> {
        val bb = ByteBuffer.allocate(total * 8).order(ByteOrder.LITTLE_ENDIAN)
        ids.forEach { bb.putLong(it) }
        RuntimeInputSpec(schema.name, TensorDtype.INT64, listOf(batch.toLong(), featDim.toLong()), rawLittleEndianBytes = bb.array())
      }
    }
  }

  fun buildScalarSpec(schema: ModelInputFieldSchema, rawValue: String): RuntimeInputSpec {
    val trimmed = rawValue.trim()
    return when (schema.dtype) {
      TensorDtype.BOOL -> RuntimeInputSpec(schema.name, TensorDtype.BOOL, emptyList(), scalarBool = trimmed.equals("true", true) || trimmed == "1")
      TensorDtype.INT64, TensorDtype.INT32 -> RuntimeInputSpec(schema.name, TensorDtype.INT64, emptyList(), scalarInt = trimmed.toLongOrNull() ?: 0L)
      else -> RuntimeInputSpec(schema.name, TensorDtype.FLOAT64, emptyList(), scalarDouble = trimmed.toDoubleOrNull() ?: 0.0)
    }
  }

  fun buildArraySpec(schema: ModelInputFieldSchema, valuesText: String, shapeText: String): RuntimeInputSpec {
    val parsedShape = shapeText.split(',').mapNotNull { it.trim().toLongOrNull() }.filter { it > 0L }
      .ifEmpty { schema.shape.ifEmpty { listOf(1L, 4L) } }
    val count = parsedShape.fold(1L) { acc, d -> acc * d }.toInt().coerceIn(1, 262_144)
    val nums = valuesText.split(',', ' ', '\n', ';')
      .mapNotNull { it.trim().toDoubleOrNull() }
    val rawBytes = when (schema.dtype) {
      TensorDtype.INT64 -> {
        val bb = ByteBuffer.allocate(count * 8).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until count) bb.putLong((nums.getOrElse(i) { 0.0 }).toLong())
        bb.array()
      }
      TensorDtype.INT32 -> {
        val bb = ByteBuffer.allocate(count * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until count) bb.putInt((nums.getOrElse(i) { 0.0 }).toInt())
        bb.array()
      }
      TensorDtype.UINT8, TensorDtype.INT8 -> {
        ByteArray(count) { i -> (nums.getOrElse(i) { 0.0 }).toInt().toByte() }
      }
      else -> {
        val floats = FloatArray(count) { i -> nums.getOrElse(i) { 0.0 }.toFloat() }
        NpyCodec.floatsToBytes(floats)
      }
    }
    return RuntimeInputSpec(schema.name, schema.dtype, parsedShape, rawLittleEndianBytes = rawBytes)
  }

  fun buildImageSpecFromUri(context: Context, uri: Uri, schema: ModelInputFieldSchema): Pair<RuntimeInputSpec, String> {
    val bitmap = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
      ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, uri)) { decoder, _, _ ->
        decoder.isMutableRequired = false
        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
      }
    } else {
      @Suppress("DEPRECATION")
      MediaStore.Images.Media.getBitmap(context.contentResolver, uri)
    }

    // If schema expects a 1D feature vector (e.g. [1, D]), extract compact visual patch + RGB features!
    if (schema.shape.size <= 2) {
      val featDim = (schema.shape.lastOrNull()?.toInt() ?: 16).coerceIn(4, 256)
      val vec = MultimodalFeatureExtractor.extractBitmapFeatures(bitmap, featDim)
      val spec = RuntimeInputSpec(
        name = schema.name,
        dtype = TensorDtype.FLOAT32,
        shape = listOf(1L, featDim.toLong()),
        rawLittleEndianBytes = NpyCodec.floatsToBytes(vec),
      )
      return spec to "${bitmap.width}x${bitmap.height} -> [$featDim] RGB+patch vector"
    }

    val targetH = schema.shape.getOrNull(2)?.toInt()?.coerceIn(8, 512)
      ?: schema.shape.getOrNull(1)?.toInt()?.coerceIn(8, 512) ?: 224
    val targetW = schema.shape.getOrNull(3)?.toInt()?.coerceIn(8, 512)
      ?: schema.shape.getOrNull(2)?.toInt()?.coerceIn(8, 512) ?: targetH
    val resized = Bitmap.createScaledBitmap(bitmap, targetW, targetH, true)
    val pixels = IntArray(targetW * targetH)
    resized.getPixels(pixels, 0, targetW, 0, 0, targetW, targetH)

    val norm = schema.preprocessing
    val shape = listOf(1L, 3L, targetH.toLong(), targetW.toLong())
    val spec = if (schema.dtype == TensorDtype.UINT8) {
      val bytes = ByteArray(3 * targetH * targetW)
      val plane = targetH * targetW
      for (i in pixels.indices) {
        val c = pixels[i]
        bytes[i] = ((c shr 16) and 0xFF).toByte()
        bytes[plane + i] = ((c shr 8) and 0xFF).toByte()
        bytes[2 * plane + i] = (c and 0xFF).toByte()
      }
      RuntimeInputSpec(schema.name, TensorDtype.UINT8, shape, rawLittleEndianBytes = bytes)
    } else {
      val plane = targetH * targetW
      val floats = FloatArray(3 * plane)
      val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
      val std = floatArrayOf(0.229f, 0.224f, 0.225f)
      for (i in pixels.indices) {
        val c = pixels[i]
        val r = ((c shr 16) and 0xFF) / 255.0f
        val g = ((c shr 8) and 0xFF) / 255.0f
        val b = (c and 0xFF) / 255.0f
        when (norm) {
          "neg_one_one" -> {
            floats[i] = r * 2f - 1f
            floats[plane + i] = g * 2f - 1f
            floats[2 * plane + i] = b * 2f - 1f
          }
          "imagenet" -> {
            floats[i] = (r - mean[0]) / std[0]
            floats[plane + i] = (g - mean[1]) / std[1]
            floats[2 * plane + i] = (b - mean[2]) / std[2]
          }
          else -> {
            floats[i] = r
            floats[plane + i] = g
            floats[2 * plane + i] = b
          }
        }
      }
      RuntimeInputSpec(schema.name, TensorDtype.FLOAT32, shape, rawLittleEndianBytes = NpyCodec.floatsToBytes(floats))
    }
    return spec to "${bitmap.width}x${bitmap.height} -> ${targetW}x${targetH} NCHW ($norm)"
  }

  fun buildFileSpec(file: File, schema: ModelInputFieldSchema): RuntimeInputSpec {
    require(file.exists() && file.isFile) { "Input file not found: ${file.name}" }
    return if (file.extension.equals("npy", ignoreCase = true)) {
      val decoded = NpyCodec.decode(file.readBytes())
      RuntimeInputSpec(schema.name, decoded.dtype, decoded.shape, rawLittleEndianBytes = decoded.rawLittleEndianBytes)
    } else {
      val text = file.readText()
      buildArraySpec(schema, text, schema.shape.joinToString(","))
    }
  }

  fun postprocessTopK(values: List<Double>, labels: List<String>, topK: Int = 5): List<Pair<String, Double>> {
    if (values.isEmpty()) return emptyList()
    val maxLogit = values.maxOrNull() ?: 0.0
    val exps = values.map { exp((it - maxLogit).coerceIn(-50.0, 50.0)) }
    val sumExp = exps.sum().coerceAtLeast(1e-12)
    return exps.mapIndexed { idx, e ->
      val label = labels.getOrNull(idx)?.takeIf { it.isNotBlank() } ?: "class_$idx"
      label to (e / sumExp)
    }.sortedByDescending { it.second }.take(topK)
  }
}
