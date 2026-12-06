package com.example.execlab.model.tensor

import com.example.execlab.core.common.TensorDtype
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class NpyArray(
  val shape: List<Long>,
  val dtype: TensorDtype,
  val rawLittleEndianBytes: ByteArray,
)

/**
 * Pure Kotlin NumPy .npy v1.0 / v2.0 binary codec.
 * Supports float32, float64, int32, int64, int16, int8, uint8, bool without JSON overhead.
 */
object NpyCodec {
  private val MAGIC = byteArrayOf(0x93.toByte(), 'N'.code.toByte(), 'U'.code.toByte(), 'M'.code.toByte(), 'P'.code.toByte(), 'Y'.code.toByte())

  fun encode(shape: List<Long>, dtype: TensorDtype, rawBytes: ByteArray): ByteArray {
    val shapeTuple = when (shape.size) {
      0 -> "()"
      1 -> "(${shape[0]},)"
      else -> "(${shape.joinToString(", ")})"
    }
    val headerBase = "{'descr': '${dtype.npyDescr}', 'fortran_order': False, 'shape': $shapeTuple, }"
    val prefixLen = 10 // magic(6) + major(1) + minor(1) + header_len(2)
    val unpaddedLen = prefixLen + headerBase.length + 1 // +1 for newline
    val padCount = (64 - (unpaddedLen % 64)) % 64
    val headerStr = headerBase + " ".repeat(padCount) + "\n"
    val headerBytes = headerStr.toByteArray(Charsets.US_ASCII)

    val out = ByteArrayOutputStream(prefixLen + headerBytes.size + rawBytes.size)
    out.write(MAGIC)
    out.write(1) // major v1.0
    out.write(0) // minor
    val lenBuf = ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN).putShort(headerBytes.size.toShort()).array()
    out.write(lenBuf)
    out.write(headerBytes)
    out.write(rawBytes)
    return out.toByteArray()
  }

  fun decode(bytes: ByteArray): NpyArray {
    require(bytes.size >= 10) { "Invalid .npy file: too short (${bytes.size} bytes)" }
    for (i in MAGIC.indices) {
      require(bytes[i] == MAGIC[i]) { "Invalid .npy magic header" }
    }
    val major = bytes[6].toInt() and 0xFF
    val dis = DataInputStream(ByteArrayInputStream(bytes, 8, bytes.size - 8))
    val headerLen: Int
    val headerOffset: Int
    if (major == 1) {
      val b0 = dis.readUnsignedByte()
      val b1 = dis.readUnsignedByte()
      headerLen = b0 or (b1 shl 8)
      headerOffset = 10
    } else if (major == 2 || major == 3) {
      val b0 = dis.readUnsignedByte()
      val b1 = dis.readUnsignedByte()
      val b2 = dis.readUnsignedByte()
      val b3 = dis.readUnsignedByte()
      headerLen = b0 or (b1 shl 8) or (b2 shl 16) or (b3 shl 24)
      headerOffset = 12
    } else {
      throw IllegalArgumentException("Unsupported .npy format version: $major")
    }
    require(headerOffset + headerLen <= bytes.size) { "Corrupted .npy header length" }
    val header = String(bytes, headerOffset, headerLen, Charsets.UTF_8)

    val descrMatch = Regex("'descr'\\s*:\\s*'([^']+)'").find(header)
      ?: throw IllegalArgumentException("Missing descr in .npy header: $header")
    val descr = descrMatch.groupValues[1]
    val dtype = TensorDtype.fromNpyDescr(descr)

    val shapeMatch = Regex("'shape'\\s*:\\s*\\(([^)]*)\\)").find(header)
      ?: throw IllegalArgumentException("Missing shape in .npy header: $header")
    val shapeBody = shapeMatch.groupValues[1].trim()
    val shape = if (shapeBody.isEmpty()) {
      emptyList()
    } else {
      shapeBody.split(',').mapNotNull { it.trim().takeIf(String::isNotEmpty)?.toLongOrNull() }
    }

    val payloadOffset = headerOffset + headerLen
    val payload = bytes.copyOfRange(payloadOffset, bytes.size)
    return NpyArray(shape = shape, dtype = dtype, rawLittleEndianBytes = payload)
  }

  fun floatsToBytes(values: FloatArray): ByteArray {
    val buf = ByteBuffer.allocate(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
    values.forEach { buf.putFloat(it) }
    return buf.array()
  }

  fun bytesToFloats(bytes: ByteArray, dtype: TensorDtype): FloatArray {
    val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    return when (dtype) {
      TensorDtype.FLOAT32 -> FloatArray(bytes.size / 4) { bb.float }
      TensorDtype.FLOAT64 -> FloatArray(bytes.size / 8) { bb.double.toFloat() }
      TensorDtype.INT32 -> FloatArray(bytes.size / 4) { bb.int.toFloat() }
      TensorDtype.INT64 -> FloatArray(bytes.size / 8) { bb.long.toFloat() }
      TensorDtype.INT16 -> FloatArray(bytes.size / 2) { bb.short.toFloat() }
      TensorDtype.INT8 -> FloatArray(bytes.size) { bytes[it].toFloat() }
      TensorDtype.UINT8 -> FloatArray(bytes.size) { (bytes[it].toInt() and 0xFF).toFloat() }
      TensorDtype.BOOL -> FloatArray(bytes.size) { if (bytes[it].toInt() != 0) 1f else 0f }
    }
  }

  fun bytesToLongs(bytes: ByteArray, dtype: TensorDtype): LongArray {
    val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    return when (dtype) {
      TensorDtype.INT64 -> LongArray(bytes.size / 8) { bb.long }
      TensorDtype.INT32 -> LongArray(bytes.size / 4) { bb.int.toLong() }
      TensorDtype.INT16 -> LongArray(bytes.size / 2) { bb.short.toLong() }
      TensorDtype.INT8 -> LongArray(bytes.size) { bytes[it].toLong() }
      TensorDtype.UINT8 -> LongArray(bytes.size) { (bytes[it].toInt() and 0xFF).toLong() }
      TensorDtype.BOOL -> LongArray(bytes.size) { if (bytes[it].toInt() != 0) 1L else 0L }
      TensorDtype.FLOAT32 -> LongArray(bytes.size / 4) { bb.float.toLong() }
      TensorDtype.FLOAT64 -> LongArray(bytes.size / 8) { bb.double.toLong() }
    }
  }

  fun bytesToInts(bytes: ByteArray, dtype: TensorDtype): IntArray {
    val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    return when (dtype) {
      TensorDtype.INT32 -> IntArray(bytes.size / 4) { bb.int }
      TensorDtype.INT64 -> IntArray(bytes.size / 8) { bb.long.toInt() }
      TensorDtype.INT16 -> IntArray(bytes.size / 2) { bb.short.toInt() }
      TensorDtype.INT8 -> IntArray(bytes.size) { bytes[it].toInt() }
      TensorDtype.UINT8 -> IntArray(bytes.size) { bytes[it].toInt() and 0xFF }
      TensorDtype.BOOL -> IntArray(bytes.size) { if (bytes[it].toInt() != 0) 1 else 0 }
      TensorDtype.FLOAT32 -> IntArray(bytes.size / 4) { bb.float.toInt() }
      TensorDtype.FLOAT64 -> IntArray(bytes.size / 8) { bb.double.toInt() }
    }
  }

  fun doublesToTypedBytes(values: DoubleArray, dtype: TensorDtype): ByteArray {
    val bb = ByteBuffer.allocate(values.size * dtype.byteSize).order(ByteOrder.LITTLE_ENDIAN)
    when (dtype) {
      TensorDtype.FLOAT32 -> values.forEach { bb.putFloat(it.toFloat()) }
      TensorDtype.FLOAT64 -> values.forEach { bb.putDouble(it) }
      TensorDtype.INT32 -> values.forEach { bb.putInt(it.toInt()) }
      TensorDtype.INT64 -> values.forEach { bb.putLong(it.toLong()) }
      TensorDtype.INT16 -> values.forEach { bb.putShort(it.toInt().toShort()) }
      TensorDtype.INT8 -> values.forEach { bb.put(it.toInt().toByte()) }
      TensorDtype.UINT8 -> values.forEach { bb.put((it.toInt() and 0xFF).toByte()) }
      TensorDtype.BOOL -> values.forEach { bb.put(if (it != 0.0) 1.toByte() else 0.toByte()) }
    }
    return bb.array()
  }
}
