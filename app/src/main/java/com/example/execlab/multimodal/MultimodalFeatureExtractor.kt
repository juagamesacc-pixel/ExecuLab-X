package com.example.execlab.multimodal

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * On-device multimodal feature extraction converting text corpora, image files,
 * video files, live audio PCM streams, and live camera YUV frames into aligned numeric tensors.
 */
object MultimodalFeatureExtractor {

  /**
   * Primary text vectorizer: combines hashed word unigram/bigram bags + character n-grams
   * + structural density stats (length, uppercase, digits, punctuation) into L2-normalized features.
   */
  fun extractTextFeatures(text: String, featureDim: Int = 16): FloatArray {
    val dim = featureDim.coerceIn(4, 512)
    val vec = FloatArray(dim)
    val clean = text.trim()
    if (clean.isEmpty()) return vec

    val reservedStats = min(4, dim)
    val hashSlots = (dim - reservedStats).coerceAtLeast(1)

    val lower = clean.lowercase()
    val words = lower.split(Regex("[^a-z0-9_]+")).filter { it.isNotBlank() }

    // Unigrams
    for (w in words) {
      val idx = ((w.hashCode() and 0x7FFFFFFF) % hashSlots)
      val sign = if ((w.hashCode() ushr 31) == 0) 1f else -1f
      vec[idx] += sign
    }
    // Bigrams
    for (i in 0 until words.size - 1) {
      val bg = "${words[i]}_${words[i + 1]}"
      val idx = ((bg.hashCode() and 0x7FFFFFFF) % hashSlots)
      vec[idx] += 0.75f
    }
    // Character 3-grams for morphological robustness
    if (lower.length >= 3) {
      for (i in 0..lower.length - 3) {
        val tri = lower.substring(i, i + 3)
        val idx = ((tri.hashCode() and 0x7FFFFFFF) % hashSlots)
        vec[idx] += 0.35f
      }
    }

    // L2 normalize hashed section
    var normSq = 0.0
    for (i in 0 until hashSlots) normSq += vec[i] * vec[i]
    val norm = sqrt(normSq).toFloat().coerceAtLeast(1e-6f)
    for (i in 0 until hashSlots) vec[i] /= norm

    // Structural signals in trailing slots
    if (dim > hashSlots) {
      val lenRatio = (clean.length / 200f).coerceIn(0f, 1f)
      val digitRatio = clean.count { it.isDigit() }.toFloat() / clean.length.coerceAtLeast(1)
      val upperRatio = clean.count { it.isUpperCase() }.toFloat() / clean.length.coerceAtLeast(1)
      val wordCountRatio = (words.size / 40f).coerceIn(0f, 1f)
      val statVals = floatArrayOf(lenRatio, digitRatio, upperRatio, wordCountRatio)
      for (s in 0 until (dim - hashSlots)) {
        vec[hashSlots + s] = statVals[s % statVals.size]
      }
    }
    return vec
  }

  fun extractImageFeaturesFromUri(context: Context, uri: Uri, featureDim: Int = 16): Pair<FloatArray, String> {
    val bmp = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
      ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, uri)) { d, _, _ ->
        d.isMutableRequired = false
        d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
      }
    } else {
      @Suppress("DEPRECATION")
      MediaStore.Images.Media.getBitmap(context.contentResolver, uri)
    }
    val vec = extractBitmapFeatures(bmp, featureDim)
    return vec to "${bmp.width}x${bmp.height}"
  }

  fun extractBitmapFeatures(bitmap: Bitmap, featureDim: Int = 16): FloatArray {
    val dim = featureDim.coerceIn(4, 256)
    val grid = Bitmap.createScaledBitmap(bitmap, 8, 8, true)
    val pixels = IntArray(64)
    grid.getPixels(pixels, 0, 8, 0, 0, 8, 8)

    var sumR = 0.0
    var sumG = 0.0
    var sumB = 0.0
    val luma = FloatArray(64)
    for (i in 0 until 64) {
      val c = pixels[i]
      val r = ((c shr 16) and 0xFF) / 255f
      val g = ((c shr 8) and 0xFF) / 255f
      val b = (c and 0xFF) / 255f
      sumR += r
      sumG += g
      sumB += b
      luma[i] = 0.299f * r + 0.587f * g + 0.114f * b
    }
    val meanR = (sumR / 64.0).toFloat()
    val meanG = (sumG / 64.0).toFloat()
    val meanB = (sumB / 64.0).toFloat()
    var edgeEnergy = 0f
    for (y in 0 until 8) {
      for (x in 0 until 7) {
        edgeEnergy += abs(luma[y * 8 + x + 1] - luma[y * 8 + x])
      }
    }
    edgeEnergy = (edgeEnergy / 56f).coerceIn(0f, 1f)

    // Quadrants average brightness
    val quad = FloatArray(4)
    for (y in 0 until 8) {
      for (x in 0 until 8) {
        val qIdx = (if (y >= 4) 2 else 0) + (if (x >= 4) 1 else 0)
        quad[qIdx] += luma[y * 8 + x] / 16f
      }
    }

    val out = FloatArray(dim)
    val base = floatArrayOf(meanR, meanG, meanB, edgeEnergy, quad[0], quad[1], quad[2], quad[3])
    for (i in 0 until dim) {
      out[i] = if (i < base.size) base[i] else luma[(i * 64) / dim]
    }
    return out
  }

  /**
   * Samples multiple video frames with MediaMetadataRetriever and produces per-frame
   * feature vectors plus overall averaged video feature vector.
   */
  fun extractVideoFeaturesFromUri(
    context: Context,
    uri: Uri,
    featureDim: Int = 16,
    frameSamples: Int = 6,
  ): Triple<FloatArray, List<Pair<Long, FloatArray>>, String> {
    val retriever = MediaMetadataRetriever()
    val frameRows = mutableListOf<Pair<Long, FloatArray>>()
    var durationMs = 0L
    try {
      retriever.setDataSource(context, uri)
      durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 1000L
      val count = frameSamples.coerceIn(1, 16)
      for (i in 0 until count) {
        val tMs = if (count == 1) 0L else (durationMs * i) / (count - 1).coerceAtLeast(1)
        val bmp = retriever.getFrameAtTime(tMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
        if (bmp != null) {
          val vec = extractBitmapFeatures(bmp, featureDim)
          frameRows.add(tMs to vec)
        }
      }
    } finally {
      runCatching { retriever.release() }
    }
    val avg = FloatArray(featureDim)
    if (frameRows.isNotEmpty()) {
      for ((_, vec) in frameRows) {
        for (i in 0 until min(featureDim, vec.size)) avg[i] += vec[i]
      }
      for (i in avg.indices) avg[i] /= frameRows.size.toFloat()
    }
    return Triple(avg, frameRows, "${frameRows.size} frames, ${durationMs}ms")
  }

  /**
   * Computes RMS amplitude, ZCR, and frequency band energy spectrum from live PCM-16 audio samples.
   */
  fun extractAudioSpectrumFeatures(
    pcm16: ShortArray,
    sampleCount: Int,
    featureDim: Int = 16,
  ): Pair<FloatArray, Float> {
    val n = sampleCount.coerceIn(1, pcm16.size)
    val dim = featureDim.coerceIn(4, 128)
    val floats = FloatArray(dim)

    var sumSq = 0.0
    var zeroCross = 0
    for (i in 0 until n) {
      val v = pcm16[i] / 32768.0
      sumSq += v * v
      if (i > 0 && ((pcm16[i] >= 0 && pcm16[i - 1] < 0) || (pcm16[i] < 0 && pcm16[i - 1] >= 0))) {
        zeroCross++
      }
    }
    val rms = sqrt(sumSq / n).toFloat().coerceIn(0f, 1f)
    val zcr = (zeroCross.toFloat() / n.coerceAtLeast(1)).coerceIn(0f, 1f)

    // Real-time low-cost Goertzel / DFT energy bins across audible spectrum
    val dftBins = (dim - 2).coerceAtLeast(2)
    val step = max(1, n / 128)
    val mCount = (n / step).coerceAtLeast(8)
    for (b in 0 until dftBins) {
      val k = 1 + b * 2
      var re = 0.0
      var im = 0.0
      for (j in 0 until mCount) {
        val sample = pcm16[j * step] / 32768.0
        val angle = 2.0 * PI * k * j / mCount
        re += sample * cos(angle)
        im -= sample * sin(angle)
      }
      val mag = sqrt(re * re + im * im) / mCount
      val dbNorm = ((log10(mag.coerceAtLeast(1e-5)) + 5.0) / 5.0).toFloat().coerceIn(0f, 1f)
      floats[b] = dbNorm
    }
    if (dim >= 2) {
      floats[dim - 2] = rms
      floats[dim - 1] = zcr
    }
    return floats to rms
  }

  /**
   * Computes spatial grid luma + edge contrast features directly from CameraX Y-plane bytes.
   */
  fun extractLumaFrameFeatures(
    lumaBytes: ByteArray,
    width: Int,
    height: Int,
    rowStride: Int,
    featureDim: Int = 16,
  ): FloatArray {
    val dim = featureDim.coerceIn(4, 128)
    val out = FloatArray(dim)
    if (width <= 0 || height <= 0 || lumaBytes.isEmpty()) return out

    val cols = 4
    val rows = 4
    val grid = FloatArray(16)
    for (gy in 0 until rows) {
      for (gx in 0 until cols) {
        val py = ((gy + 0.5f) * height / rows).toInt().coerceIn(0, height - 1)
        val px = ((gx + 0.5f) * width / cols).toInt().coerceIn(0, width - 1)
        val idx = py * rowStride + px
        val v = if (idx in lumaBytes.indices) (lumaBytes[idx].toInt() and 0xFF) / 255f else 0f
        grid[gy * cols + gx] = v
      }
    }
    for (i in 0 until dim) {
      out[i] = grid[i % grid.size]
    }
    return out
  }
}
