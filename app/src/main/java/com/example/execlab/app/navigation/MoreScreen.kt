package com.example.execlab.app.navigation

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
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
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowRight
import androidx.compose.material.icons.outlined.Dataset
import androidx.compose.material.icons.outlined.DeveloperBoard
import androidx.compose.material.icons.outlined.Hub
import androidx.compose.material.icons.outlined.ModelTraining
import androidx.compose.material.icons.outlined.PlayCircle
import androidx.compose.material.icons.outlined.Science
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.execlab.feature.workspace.ExecuLabViewModel
import com.example.execlab.feature.workspace.SectionHeader
import com.example.execlab.feature.workspace.StatusPill
import com.example.execlab.feature.workspace.StudioCard

private data class MoreModuleItem(
  val route: String,
  val title: String,
  val subtitle: String,
  val icon: ImageVector,
  val badge: String?,
)

@Composable
fun MoreScreen(
  viewModel: ExecuLabViewModel,
  onNavigate: (String) -> Unit,
) {
  val models by viewModel.models.collectAsStateWithLifecycle()
  val trainingModels by viewModel.trainingModels.collectAsStateWithLifecycle()
  val trainingJobs by viewModel.trainingJobs.collectAsStateWithLifecycle()
  val datasets by viewModel.datasets.collectAsStateWithLifecycle()
  val experiments by viewModel.experiments.collectAsStateWithLifecycle()
  val mcpState by viewModel.mcpServerState.collectAsStateWithLifecycle()
  val hw by viewModel.hardwareProfile.collectAsStateWithLifecycle()
  val policy by viewModel.securityPolicy.collectAsStateWithLifecycle()

  val modules = listOf(
    MoreModuleItem(
      route = "training",
      title = "Model Training Lab",
      subtitle = "Create variable architectures (MLP/Conv1D/Residual/LayerNorm), train with Burn/NumPy & export weights",
      icon = Icons.Outlined.ModelTraining,
      badge = "${trainingModels.size} models • ${trainingJobs.size} runs",
    ),
    MoreModuleItem(
      route = "inference",
      title = "Inference Workbench",
      subtitle = "Schema-driven inputs (text, image, video, live audio/camera stream) & Tensor Lab",
      icon = Icons.Outlined.PlayCircle,
      badge = "${models.size} models",
    ),
    MoreModuleItem(
      route = "datasets",
      title = "Datasets Workbench",
      subtitle = "Create, import (CSV/JSON/JSONL/TXT/NPY), edit records, inspect schema & split",
      icon = Icons.Outlined.Dataset,
      badge = "${datasets.size} datasets",
    ),
    MoreModuleItem(
      route = "experiments",
      title = "Experiments Lab",
      subtitle = "Run reproducible pipelines linking models, datasets, Python scripts & metrics",
      icon = Icons.Outlined.Science,
      badge = "${experiments.size} runs",
    ),
    MoreModuleItem(
      route = "hardware",
      title = "Hardware & Benchmarks",
      subtitle = "Device vs model vs runtime vs actual backend matrix, thermals & latency runs",
      icon = Icons.Outlined.DeveloperBoard,
      badge = hw?.primaryAbi ?: "inspect",
    ),
    MoreModuleItem(
      route = "mcp",
      title = "MCP Control Center",
      subtitle = "Embedded JSON-RPC 2.0 HTTP/SSE server, tool inspector, approvals & live logs",
      icon = Icons.Outlined.Hub,
      badge = if (mcpState.running) ":${mcpState.port}" else "STOPPED",
    ),
    MoreModuleItem(
      route = "settings",
      title = "Settings & Security",
      subtitle = "Sandboxing, network/shell guard, bearer token auth & workspace storage",
      icon = Icons.Outlined.Settings,
      badge = if (policy.localhostOnly) "Localhost" else "Opt-in LAN",
    ),
  )

  LazyColumn(
    modifier = Modifier
      .fillMaxSize()
      .testTag("more_screen"),
    contentPadding = PaddingValues(12.dp),
    verticalArrangement = Arrangement.spacedBy(10.dp),
  ) {
    item {
      SectionHeader(
        title = "Laboratory Workbenches",
        subtitle = "Specialized workspaces synchronized via Room + EventBus + MCP",
      )
    }
    items(modules, key = { it.route }) { item ->
      StudioCard(
        modifier = Modifier
          .clickable { onNavigate(item.route) }
          .testTag("more_${item.route}"),
      ) {
        Row(
          modifier = Modifier.fillMaxWidth(),
          verticalAlignment = Alignment.CenterVertically,
          horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
          Icon(
            imageVector = item.icon,
            contentDescription = item.title,
            tint = MaterialTheme.colorScheme.primary,
            modifier = Modifier.size(26.dp),
          )
          Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
            Row(
              modifier = Modifier.fillMaxWidth(),
              horizontalArrangement = Arrangement.SpaceBetween,
              verticalAlignment = Alignment.CenterVertically,
            ) {
              Text(item.title, style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.onSurface)
              item.badge?.let { badge ->
                StatusPill(label = badge, color = MaterialTheme.colorScheme.primary)
              }
            }
            Text(
              item.subtitle,
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
          Icon(
            imageVector = Icons.AutoMirrored.Outlined.KeyboardArrowRight,
            contentDescription = "Open ${item.title}",
            tint = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
      }
    }
    item { Spacer(Modifier.height(16.dp)) }
  }
}
