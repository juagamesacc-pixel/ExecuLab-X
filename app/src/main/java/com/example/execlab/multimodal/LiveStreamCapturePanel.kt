package com.example.execlab.multimodal

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.CameraAlt
import androidx.compose.material.icons.outlined.Mic
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.example.execlab.feature.workspace.StatusPill
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.concurrent.Executors

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun LiveStreamCapturePanel(
  featureDim: Int,
  onFeatureFrame: (features: FloatArray, modality: String) -> Unit,
  modifier: Modifier = Modifier,
) {
  val context = LocalContext.current
  val lifecycleOwner = LocalLifecycleOwner.current

  var audioGranted by remember {
    mutableStateOf(
      ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
    )
  }
  var cameraGranted by remember {
    mutableStateOf(
      ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
    )
  }
  var audioStreaming by remember { mutableStateOf(false) }
  var cameraStreaming by remember { mutableStateOf(false) }
  var audioRms by remember { mutableFloatStateOf(0f) }
  var lastFrameSummary by remember { mutableStateOf("Idle") }
  var permissionNotice by remember { mutableStateOf<String?>(null) }

  val audioPermissionLauncher = rememberLauncherForActivityResult(
    ActivityResultContracts.RequestPermission()
  ) { granted ->
    audioGranted = granted
    if (granted) {
      audioStreaming = true
      permissionNotice = null
    } else {
      permissionNotice = "Microphone permission denied. Grant RECORD_AUDIO in Android Settings to stream live audio."
    }
  }

  val cameraPermissionLauncher = rememberLauncherForActivityResult(
    ActivityResultContracts.RequestPermission()
  ) { granted ->
    cameraGranted = granted
    if (granted) {
      cameraStreaming = true
      permissionNotice = null
    } else {
      permissionNotice = "Camera permission denied. Grant CAMERA in Android Settings to stream live video."
    }
  }

  // Real Android AudioRecord live stream
  DisposableEffect(audioStreaming, audioGranted, featureDim) {
    if (!audioStreaming || !audioGranted) {
      return@DisposableEffect onDispose {}
    }
    val hasPerm = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
    if (!hasPerm) {
      return@DisposableEffect onDispose {}
    }
    val sampleRate = 16000
    val minBuf = AudioRecord.getMinBufferSize(
      sampleRate,
      AudioFormat.CHANNEL_IN_MONO,
      AudioFormat.ENCODING_PCM_16BIT,
    ).coerceAtLeast(2048)

    @SuppressLint("MissingPermission")
    val recorder = runCatching {
      AudioRecord(
        MediaRecorder.AudioSource.MIC,
        sampleRate,
        AudioFormat.CHANNEL_IN_MONO,
        AudioFormat.ENCODING_PCM_16BIT,
        minBuf,
      )
    }.getOrNull()

    if (recorder == null || recorder.state != AudioRecord.STATE_INITIALIZED) {
      lastFrameSummary = "AudioRecord unavailable on this hardware"
      audioStreaming = false
      recorder?.release()
      return@DisposableEffect onDispose {}
    }

    val ioScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    ioScope.launch {
      val buf = ShortArray(1024)
      runCatching { recorder.startRecording() }
      var lastEmitMs = 0L
      while (isActive && audioStreaming) {
        val read = recorder.read(buf, 0, buf.size)
        if (read > 0) {
          val (vec, rms) = MultimodalFeatureExtractor.extractAudioSpectrumFeatures(buf, read, featureDim)
          audioRms = rms
          val now = System.currentTimeMillis()
          if (now - lastEmitMs >= 250L) {
            lastEmitMs = now
            lastFrameSummary = "Audio RMS=${"%.3f".format(rms)} (${vec.size} spectral bins)"
            onFeatureFrame(vec, "live_audio")
          }
        }
      }
      runCatching { recorder.stop() }
      runCatching { recorder.release() }
    }

    onDispose {
      ioScope.cancel()
    }
  }

  Column(
    modifier = modifier.fillMaxWidth(),
    verticalArrangement = Arrangement.spacedBy(8.dp),
  ) {
    FlowRow(
      horizontalArrangement = Arrangement.spacedBy(8.dp),
      verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
      if (!audioStreaming) {
        Button(
          onClick = {
            if (audioGranted) audioStreaming = true
            else audioPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
          },
          modifier = Modifier.testTag("start_live_audio_stream_btn"),
        ) {
          Icon(Icons.Outlined.Mic, contentDescription = "Start live audio stream", modifier = Modifier.size(16.dp))
          Text(" Live Audio Stream")
        }
      } else {
        OutlinedButton(
          onClick = { audioStreaming = false },
          modifier = Modifier.testTag("stop_live_audio_stream_btn"),
        ) {
          Icon(Icons.Outlined.Stop, contentDescription = "Stop live audio stream", modifier = Modifier.size(16.dp))
          Text(" Stop Audio")
        }
      }

      if (!cameraStreaming) {
        Button(
          onClick = {
            if (cameraGranted) cameraStreaming = true
            else cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
          },
          modifier = Modifier.testTag("start_live_camera_stream_btn"),
        ) {
          Icon(Icons.Outlined.CameraAlt, contentDescription = "Start live camera stream", modifier = Modifier.size(16.dp))
          Text(" Live Camera Stream")
        }
      } else {
        OutlinedButton(
          onClick = { cameraStreaming = false },
          modifier = Modifier.testTag("stop_live_camera_stream_btn"),
        ) {
          Icon(Icons.Outlined.Stop, contentDescription = "Stop live camera stream", modifier = Modifier.size(16.dp))
          Text(" Stop Camera")
        }
      }

      StatusPill(
        label = lastFrameSummary,
        color = if (audioStreaming || cameraStreaming) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.onSurfaceVariant,
      )
    }

    permissionNotice?.let { notice ->
      Text(
        notice,
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.error,
      )
    }

    if (audioStreaming) {
      Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text("Live Microphone Energy (16kHz PCM -> $featureDim spectral features)", style = MaterialTheme.typography.labelSmall)
        LinearProgressIndicator(
          progress = { (audioRms * 4f).coerceIn(0f, 1f) },
          modifier = Modifier.fillMaxWidth().height(8.dp),
        )
      }
    }

    if (cameraStreaming && cameraGranted) {
      val analysisExecutor = remember { Executors.newSingleThreadExecutor() }
      DisposableEffect(cameraStreaming) {
        onDispose { analysisExecutor.shutdown() }
      }
      Box(
        modifier = Modifier
          .fillMaxWidth()
          .height(180.dp)
          .background(MaterialTheme.colorScheme.surfaceVariant, MaterialTheme.shapes.small),
        contentAlignment = Alignment.BottomStart,
      ) {
        AndroidView(
          factory = { ctx ->
            val previewView = PreviewView(ctx)
            val providerFuture = ProcessCameraProvider.getInstance(ctx)
            providerFuture.addListener({
              runCatching {
                val provider = providerFuture.get()
                val preview = Preview.Builder().build().also {
                  it.surfaceProvider = previewView.surfaceProvider
                }
                var lastEmit = 0L
                val analysis = ImageAnalysis.Builder()
                  .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                  .build()
                analysis.setAnalyzer(analysisExecutor) { proxy ->
                  try {
                    val now = System.currentTimeMillis()
                    if (now - lastEmit >= 350L) {
                      lastEmit = now
                      val plane = proxy.planes.firstOrNull()
                      if (plane != null) {
                        val buf = plane.buffer
                        val bytes = ByteArray(buf.remaining())
                        buf.get(bytes)
                        val vec = MultimodalFeatureExtractor.extractLumaFrameFeatures(
                          lumaBytes = bytes,
                          width = proxy.width,
                          height = proxy.height,
                          rowStride = plane.rowStride,
                          featureDim = featureDim,
                        )
                        lastFrameSummary = "Camera ${proxy.width}x${proxy.height} (${vec.size}D)"
                        onFeatureFrame(vec, "live_camera")
                      }
                    }
                  } finally {
                    proxy.close()
                  }
                }
                provider.unbindAll()
                provider.bindToLifecycle(
                  lifecycleOwner,
                  CameraSelector.DEFAULT_BACK_CAMERA,
                  preview,
                  analysis,
                )
              }.onFailure {
                lastFrameSummary = "CameraX init failed: ${it.message}"
              }
            }, ContextCompat.getMainExecutor(ctx))
            previewView
          },
          modifier = Modifier.fillMaxWidth().height(180.dp),
        )
        Text(
          "Live CameraX YUV Feature Stream",
          style = MaterialTheme.typography.labelSmall,
          color = MaterialTheme.colorScheme.onPrimary,
          modifier = Modifier
            .padding(6.dp)
            .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.75f), MaterialTheme.shapes.small)
            .padding(horizontal = 6.dp, vertical = 2.dp),
        )
      }
    }
  }
}
