package com.example.execlab.runtime

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Bolt
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import com.example.execlab.data.repositories.RuntimeStatusSnapshot
import com.example.execlab.executorch.hardware.HardwareProfile
import com.example.execlab.feature.workspace.StatusPill
import com.example.execlab.feature.workspace.StudioCard

/**
 * Global right-edge sliding drawer allowing instant switching between Vulkan GPU (Burn WGPU)
 * and XNNPACK / CPU execution across inference, training, and hardware benchmarks.
 */
@Composable
fun VulkanSlidingPanel(
  visible: Boolean,
  vulkanEnabled: Boolean,
  runtimeStatus: RuntimeStatusSnapshot,
  hardwareProfile: HardwareProfile?,
  onToggleVulkan: (Boolean) -> Unit,
  onReprobe: () -> Unit,
  onDismiss: () -> Unit,
) {
  Box(modifier = Modifier.fillMaxSize()) {
    AnimatedVisibility(
      visible = visible,
      enter = fadeIn(),
      exit = fadeOut(),
    ) {
      Box(
        modifier = Modifier
          .fillMaxSize()
          .background(MaterialTheme.colorScheme.scrim.copy(alpha = 0.45f))
          .clickable(
            interactionSource = remember { MutableInteractionSource() },
            indication = null,
            onClick = onDismiss,
          ),
      )
    }

    AnimatedVisibility(
      visible = visible,
      enter = slideInHorizontally(initialOffsetX = { it }),
      exit = slideOutHorizontally(targetOffsetX = { it }),
      modifier = Modifier.align(Alignment.CenterEnd),
    ) {
      Surface(
        modifier = Modifier
          .widthIn(min = 290.dp, max = 360.dp)
          .fillMaxHeight()
          .testTag("vulkan_sliding_panel"),
        tonalElevation = 8.dp,
        shadowElevation = 12.dp,
        color = MaterialTheme.colorScheme.surface,
      ) {
        Column(
          modifier = Modifier
            .fillMaxSize()
            .statusBarsPadding()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
          verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
          Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Row(
              horizontalArrangement = Arrangement.spacedBy(8.dp),
              verticalAlignment = Alignment.CenterVertically,
            ) {
              Icon(
                imageVector = Icons.Outlined.Bolt,
                contentDescription = "Compute Engine",
                tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier.size(22.dp),
              )
              Text(
                text = "Compute Acceleration",
                style = MaterialTheme.typography.titleMedium,
                color = MaterialTheme.colorScheme.onSurface,
              )
            }
            IconButton(
              onClick = onDismiss,
              modifier = Modifier
                .minimumInteractiveComponentSize()
                .testTag("vulkan_panel_close"),
            ) {
              Icon(Icons.Outlined.Close, contentDescription = "Close compute panel")
            }
          }

          HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)

          StudioCard(
            borderColor = if (vulkanEnabled) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.outlineVariant,
          ) {
            Row(
              modifier = Modifier.fillMaxWidth(),
              horizontalArrangement = Arrangement.SpaceBetween,
              verticalAlignment = Alignment.CenterVertically,
            ) {
              Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                  text = if (vulkanEnabled) "Vulkan GPU Mode ON" else "Vulkan OFF (XNNPACK CPU)",
                  style = MaterialTheme.typography.titleSmall,
                  color = MaterialTheme.colorScheme.onSurface,
                )
                Text(
                  text = if (vulkanEnabled) {
                    "Uses Rust Burn WGPU Vulkan compute wherever supported; cleanly falls back to XNNPACK/Flex CPU if unavailable."
                  } else {
                    "Forces XNNPACK / Burn Flex CPU across all training, inference, and hardware benchmark runs."
                  },
                  style = MaterialTheme.typography.bodySmall,
                  color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
              }
              Switch(
                checked = vulkanEnabled,
                onCheckedChange = onToggleVulkan,
                modifier = Modifier.testTag("vulkan_global_switch"),
              )
            }
          }

          StudioCard {
            Text("Hardware & Burn Native Status", style = MaterialTheme.typography.titleSmall)
            Row(
              modifier = Modifier.fillMaxWidth(),
              horizontalArrangement = Arrangement.SpaceBetween,
              verticalAlignment = Alignment.CenterVertically,
            ) {
              Text("Active Runtime", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
              StatusPill(
                label = runtimeStatus.activeBackend,
                color = if (vulkanEnabled) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.primary,
              )
            }
            StatusRow(
              label = "Target Architecture",
              value = hardwareProfile?.primaryAbi ?: "arm64-v8a",
            )
            StatusRow(
              label = "libburn_lab.so JNI",
              value = if (runtimeStatus.burnNativeLoaded) "Loaded (${runtimeStatus.burnVersion})" else "Not loaded (CPU fallback)",
            )
            StatusRow(
              label = "Device Vulkan HW",
              value = if (runtimeStatus.vulkanHardwareSupported) {
                "Supported (${hardwareProfile?.vulkanVersionString ?: "Vulkan"})"
              } else {
                "Not detected"
              },
            )
            StatusRow(
              label = "WGPU Vulkan Adapter",
              value = if (runtimeStatus.vulkanWgpuReady) "Ready" else "Unavailable",
            )
            StatusRow(
              label = "XNNPACK / Flex CPU",
              value = "Always Ready",
            )
          }

          OutlinedButton(
            onClick = onReprobe,
            modifier = Modifier
              .fillMaxWidth()
              .testTag("vulkan_reprobe_btn"),
          ) {
            Icon(Icons.Outlined.Refresh, contentDescription = "Re-probe runtime", modifier = Modifier.size(16.dp))
            Text(" Re-probe Vulkan & Burn")
          }

          Spacer(Modifier.height(8.dp))
        }
      }
    }
  }
}

@Composable
private fun StatusRow(label: String, value: String) {
  Row(
    modifier = Modifier.fillMaxWidth(),
    horizontalArrangement = Arrangement.SpaceBetween,
    verticalAlignment = Alignment.CenterVertically,
  ) {
    Text(label, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    Text(value, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurface)
  }
}
