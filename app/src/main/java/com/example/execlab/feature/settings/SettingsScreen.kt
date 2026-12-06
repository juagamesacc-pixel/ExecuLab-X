package com.example.execlab.feature.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Lock
import androidx.compose.material.icons.outlined.Storage
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.execlab.feature.workspace.ExecuLabViewModel
import com.example.execlab.feature.workspace.SectionHeader
import com.example.execlab.feature.workspace.StudioCard
import com.example.execlab.feature.workspace.formatBytes
import com.example.ui.theme.MonoFontFamily

@Composable
fun SettingsScreen(viewModel: ExecuLabViewModel) {
  val policy by viewModel.securityPolicy.collectAsStateWithLifecycle()
  val storage by viewModel.storageBreakdown.collectAsStateWithLifecycle()

  LaunchedEffect(Unit) {
    viewModel.refreshStorageBreakdown()
  }

  LazyColumn(
    modifier = Modifier
      .fillMaxSize()
      .testTag("settings_screen"),
    contentPadding = PaddingValues(12.dp),
    verticalArrangement = Arrangement.spacedBy(10.dp),
  ) {
    item {
      StudioCard {
        SectionHeader(
          title = "Security & Execution Trust Model",
          subtitle = "Chaquopy runs inside app process; project scoping & approval enforce boundaries",
          icon = Icons.Outlined.Lock,
        )
        PolicyToggle(
          title = "Require Approval for MCP Python Execution",
          subtitle = "Pause LLM-generated Python scripts until inspected and approved in MCP Control Center",
          checked = policy.requireApprovalForMcpPython,
          onChange = { v -> viewModel.updateSecurityPolicy { it.copy(requireApprovalForMcpPython = v) } },
        )
        PolicyToggle(
          title = "Allow Network in MCP Python (Default OFF)",
          subtitle = "Non-localhost sockets remain blocked in Python unless explicitly enabled",
          checked = policy.mcpNetworkForPythonDefault,
          onChange = { v -> viewModel.updateSecurityPolicy { it.copy(mcpNetworkForPythonDefault = v) } },
        )
        PolicyToggle(
          title = "Enable Remote MCP Access (0.0.0.0)",
          subtitle = "Default is localhost-only (127.0.0.1). Remote clients require Bearer token authentication.",
          checked = policy.remoteAccessEnabled,
          onChange = { v -> viewModel.updateSecurityPolicy { it.copy(remoteAccessEnabled = v) } },
        )
        PolicyToggle(
          title = "Redact Secrets in Logs & MCP Responses",
          subtitle = "Automatically strips bearer tokens and credential patterns from outputs",
          checked = policy.secretRedactionEnabled,
          onChange = { v -> viewModel.updateSecurityPolicy { it.copy(secretRedactionEnabled = v) } },
        )
        PolicyToggle(
          title = "Enable Bearer Authentication",
          subtitle = "Require Bearer token for Cloudflare tunnel and remote LAN MCP clients (turn off for open access)",
          checked = policy.authEnabled,
          onChange = { v -> viewModel.updateSecurityPolicy { it.copy(authEnabled = v) } },
          switchTestTag = "settings_auth_toggle_switch",
        )
        Text(
          "MCP Bearer Token (${if (policy.authEnabled) "Active" else "Bypassed"}): ${policy.authToken.take(10)}••••••••",
          style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp, color = MaterialTheme.colorScheme.primary),
        )
        OutlinedButton(onClick = { viewModel.rotateMcpToken() }) {
          Text("Rotate Bearer Token", style = MaterialTheme.typography.labelMedium)
        }
      }
    }

    item {
      StudioCard {
        SectionHeader(
          title = "Storage & Bundle Management",
          subtitle = "App-private storage isolated by subsystem",
          icon = Icons.Outlined.Storage,
          trailing = {
            OutlinedButton(onClick = { viewModel.refreshStorageBreakdown() }) {
              Text("Refresh", style = MaterialTheme.typography.labelSmall)
            }
          },
        )
        storage?.let { s ->
          StorageRow("Projects Workspace", s.projectsBytes)
          StorageRow("Model Artifacts", s.modelsBytes)
          StorageRow("Datasets", s.datasetsBytes)
          StorageRow("Tensors (.npy)", s.tensorsBytes)
          StorageRow("Experiments & Logs", s.experimentsBytes + s.logsBytes)
          StorageRow("Temp Cache", s.cacheBytes)
          StorageRow("Total Managed Storage", s.totalBytes, highlight = true)
        }
        Button(
          onClick = { viewModel.exportActiveProjectBundle() },
          modifier = Modifier.fillMaxWidth(),
        ) {
          Text("Export Active Project Bundle (.zip)")
        }
      }
    }

    item {
      StudioCard {
        SectionHeader(title = "Architecture & Compatibility Notes")
        Text(
          "• Single Source of Truth: UI, Python SDK (`execlab`), and MCP server invoke identical Kotlin services.\n" +
            "• Embedded Python: Chaquopy 17.2.0 (CPython 3.11, 64-bit arm64-v8a only) + NumPy native wheel.\n" +
            "• Compute & Training Engine: Rust Burn 0.22 (Vulkan WGPU GPU / Flex CPU) + XNNPACK CPU fallback via global Vulkan sliding drawer.\n" +
            "• Remote Tunneling: Bundled Cloudflare `trycloudflare` binary exposes MCP over HTTPS with enforced Bearer token authentication.\n" +
            "• Security Note: Embedded Python shares the app UID; untrusted code should require user approval.",
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
      }
    }
  }
}

@Composable
private fun PolicyToggle(
  title: String,
  subtitle: String,
  checked: Boolean,
  onChange: (Boolean) -> Unit,
  switchTestTag: String? = null,
) {
  Row(
    modifier = Modifier.fillMaxWidth(),
    horizontalArrangement = Arrangement.SpaceBetween,
    verticalAlignment = Alignment.CenterVertically,
  ) {
    androidx.compose.foundation.layout.Column(modifier = Modifier.weight(1f)) {
      Text(title, style = MaterialTheme.typography.titleSmall)
      Text(subtitle, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
    Switch(
      checked = checked,
      onCheckedChange = onChange,
      modifier = if (switchTestTag != null) Modifier.testTag(switchTestTag) else Modifier,
    )
  }
}

@Composable
private fun StorageRow(label: String, bytes: Long, highlight: Boolean = false) {
  Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
    Text(label, style = MaterialTheme.typography.bodySmall, color = if (highlight) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface)
    Text(formatBytes(bytes), style = TextStyle(fontFamily = MonoFontFamily, fontSize = 12.sp, color = if (highlight) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant))
  }
}
