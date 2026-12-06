package com.example.execlab.feature.hardware

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.DeveloperBoard
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Speed
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.ModelFormat
import com.example.execlab.feature.workspace.EmptyStudioState
import com.example.execlab.feature.workspace.ExecuLabViewModel
import com.example.execlab.feature.workspace.SectionHeader
import com.example.execlab.feature.workspace.StatusPill
import com.example.execlab.feature.workspace.StudioCard
import com.example.ui.theme.MonoFontFamily
import org.json.JSONArray

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun HardwareScreen(viewModel: ExecuLabViewModel) {
  val hw by viewModel.hardwareProfile.collectAsStateWithLifecycle()
  val runtimeStatus by viewModel.runtimeStatus.collectAsStateWithLifecycle()
  val models by viewModel.models.collectAsStateWithLifecycle()
  val benchmarks by viewModel.benchmarks.collectAsStateWithLifecycle()
  val lastResult by viewModel.lastInferenceResult.collectAsStateWithLifecycle()

  val runnableModels = models.filter {
    it.format == ModelFormat.BURN_WEIGHTS.wireName || it.format == ModelFormat.MODEL_BUNDLE.wireName
  }

  LazyColumn(
    modifier = Modifier
      .fillMaxSize()
      .testTag("hardware_screen"),
    contentPadding = PaddingValues(12.dp),
    verticalArrangement = Arrangement.spacedBy(10.dp),
  ) {
    item {
      StudioCard {
        SectionHeader(
          title = "Hardware & Acceleration Diagnostics",
          subtitle = "Device Available vs Model Supported vs Runtime Selected vs Actually Used",
          icon = Icons.Outlined.DeveloperBoard,
          trailing = {
            OutlinedButton(onClick = { viewModel.refreshHardware() }) {
              Icon(Icons.Outlined.Refresh, contentDescription = "Refresh hardware", modifier = Modifier.size(15.dp))
              Text(" Probe", style = MaterialTheme.typography.labelMedium)
            }
          },
        )
        Text("Last Runtime Executed Backend: ${lastResult?.actualBackend ?: runtimeStatus.activeBackend}", style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.secondary)
        hw?.let { h ->
          Text("Device: ${h.deviceModel} (Android ${h.androidVersion}, API ${h.apiLevel})", style = MaterialTheme.typography.bodySmall)
          Text("CPU: ${h.cpuHardware} • ${h.cpuCores} cores • Primary ABI: ${h.primaryAbi}", style = MaterialTheme.typography.bodySmall)
          Text("ABIs: ${h.supportedAbis.joinToString()}", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
          if (h.cpuFeatures.isNotEmpty()) {
            Text("ISA Features: ${h.cpuFeatures.joinToString(" ")}", style = TextStyle(fontFamily = MonoFontFamily, fontSize = 10.sp, color = MaterialTheme.colorScheme.onSurfaceVariant))
          }
          Text("GPU: ${h.gpuRenderer} (${h.gpuVendor})", style = MaterialTheme.typography.bodySmall)
          Text(
            "Vulkan: supported=${h.vulkanSupported}, version=${h.vulkanVersionString}, level=${h.vulkanLevel}, compute=${h.vulkanComputeSupported}",
            style = MaterialTheme.typography.labelSmall,
            color = if (h.vulkanSupported) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.onSurfaceVariant,
          )
          Text("Memory: ${h.availableRamMb} MB free / ${h.totalRamMb} MB total", style = MaterialTheme.typography.bodySmall)
          if (h.thermalReadings.isNotEmpty()) {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
              h.thermalReadings.forEach { t ->
                StatusPill(label = "${t.zoneName}: ${"%.1f".format(t.celsius)}°C", color = MaterialTheme.colorScheme.tertiary)
              }
            }
          }
        }
      }
    }

    hw?.let { h ->
      item {
        StudioCard {
          SectionHeader(
            title = "1. Device Available & Compiled Runtime Delegates",
            subtitle = "Hardware capability never guarantees a model was lowered for that delegate",
          )
          h.availableBackends.forEach { b ->
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
              Column(modifier = Modifier.weight(1f)) {
                Text(b.backend.displayName, style = MaterialTheme.typography.titleSmall)
                Text(b.note, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
              }
              StatusPill(
                label = if (b.hardwarePresent && b.runtimeDelegateCompiledIn) "AVAILABLE" else if (b.runtimeDelegateCompiledIn) "NO HW" else "NOT BUNDLED",
                color = if (b.hardwarePresent && b.runtimeDelegateCompiledIn) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.tertiary,
              )
            }
          }
        }
      }

      if (models.isNotEmpty()) {
        item {
          StudioCard {
            SectionHeader(
              title = "2. Per-Model Backend Truthfulness Matrix",
              subtitle = "Model Supported vs Runtime Selected vs Actually Used",
            )
            models.forEach { m ->
              val supported = runCatching {
                val arr = JSONArray(m.supportedBackendsJson)
                List(arr.length()) { arr.getString(it) }
              }.getOrDefault(emptyList())
              val lastActual = if (lastResult?.modelId == m.id) lastResult?.actualBackend else benchmarks.firstOrNull { it.modelId == m.id }?.actualBackend
              Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(m.name, style = MaterialTheme.typography.titleSmall)
                Text(
                  "Model Supported: ${supported.ifEmpty { listOf("none") }.joinToString()} • " +
                    "Runtime Selected: ${m.selectedBackend} • " +
                    "Actually Used: ${lastActual ?: "Not yet executed"}",
                  style = MaterialTheme.typography.labelSmall,
                  color = MaterialTheme.colorScheme.primary,
                )
              }
            }
          }
        }
      }

      item {
        StudioCard {
          SectionHeader(title = "Verified Build Compatibility Matrix")
          h.compatibilityMatrix.forEach { (k, v) ->
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
              Text(k, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
              Text(v, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary)
            }
          }
        }
      }
    }

    item {
      StudioCard {
        SectionHeader(
          title = "Hardware Benchmark Center",
          subtitle = "Warmup runs, P50/P90/P95 latency, throughput & fallback detection",
          icon = Icons.Outlined.Speed,
        )
        if (runnableModels.isEmpty()) {
          EmptyStudioState(
            icon = Icons.Outlined.Speed,
            title = "No Burn Models to Benchmark",
            hint = "Train/export or import a Burn weights (.weights.json) or bundle (.zip) model in Models/Training to benchmark Vulkan vs XNNPACK.",
          )
        } else {
          runnableModels.forEach { m ->
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
              Text(m.name, style = MaterialTheme.typography.titleSmall, modifier = Modifier.weight(1f))
              Button(onClick = { viewModel.runBenchmarkJob(m.id, "forward", listOf(BackendType.VULKAN, BackendType.XNNPACK)) }) {
                Text("Benchmark Vulkan vs XNNPACK", style = MaterialTheme.typography.labelSmall)
              }
            }
          }
        }
      }
    }

    items(benchmarks, key = { it.id }) { b ->
      StudioCard {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
          Text("${b.requestedBackend.uppercase()} → ${b.actualBackend}", style = MaterialTheme.typography.titleSmall)
          StatusPill(
            label = if (b.fallbackOccurred) "FALLBACK" else "${"%.2f".format(b.medianLatencyMs)} ms",
            color = if (b.fallbackOccurred) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.secondary,
          )
        }
        Text(
          "P50=${"%.2f".format(b.medianLatencyMs)}ms  P90=${"%.2f".format(b.p90LatencyMs)}ms  P95=${"%.2f".format(b.p95LatencyMs)}ms  Throughput=${"%.1f".format(b.throughputPerSec)} inf/s  PeakPSS=${"%.1f".format(b.peakMemoryMb)}MB",
          style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp, color = MaterialTheme.colorScheme.primary),
        )
        if (b.thermalStartC != null || b.thermalEndC != null) {
          Text("Thermal: ${b.thermalStartC ?: "?"}°C -> ${b.thermalEndC ?: "?"}°C", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
      }
    }

    item { Spacer(Modifier.height(16.dp)) }
  }
}
