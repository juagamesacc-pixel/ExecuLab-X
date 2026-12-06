package com.example.execlab.feature.home

import androidx.compose.foundation.clickable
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
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.Cancel
import androidx.compose.material.icons.outlined.Code
import androidx.compose.material.icons.outlined.Dataset
import androidx.compose.material.icons.outlined.DeveloperBoard
import androidx.compose.material.icons.outlined.Folder
import androidx.compose.material.icons.outlined.Hub
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.ModelTraining
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Science
import androidx.compose.material.icons.outlined.Storage
import androidx.compose.material.icons.outlined.UploadFile
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.execlab.core.common.JobStatus
import com.example.execlab.feature.workspace.EmptyStudioState
import com.example.execlab.feature.workspace.ExecuLabViewModel
import com.example.execlab.feature.workspace.SectionHeader
import com.example.execlab.feature.workspace.SimpleCreateDialog
import com.example.execlab.feature.workspace.StatusPill
import com.example.execlab.feature.workspace.StudioCard
import com.example.execlab.feature.workspace.formatBytes

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun HomeScreen(
  viewModel: ExecuLabViewModel,
  onNavigate: (String) -> Unit,
  onPickModelFile: () -> Unit,
) {
  val projects by viewModel.projects.collectAsStateWithLifecycle()
  val activeProjectId by viewModel.activeProjectId.collectAsStateWithLifecycle()
  val activeFiles by viewModel.activeFiles.collectAsStateWithLifecycle()
  val runtimeStatus by viewModel.runtimeStatus.collectAsStateWithLifecycle()
  val mcpState by viewModel.mcpServerState.collectAsStateWithLifecycle()
  val hw by viewModel.hardwareProfile.collectAsStateWithLifecycle()
  val models by viewModel.models.collectAsStateWithLifecycle()
  val datasets by viewModel.datasets.collectAsStateWithLifecycle()
  val jobs by viewModel.jobs.collectAsStateWithLifecycle()
  val experiments by viewModel.experiments.collectAsStateWithLifecycle()
  val trainingModels by viewModel.trainingModels.collectAsStateWithLifecycle()
  val trainingJobs by viewModel.trainingJobs.collectAsStateWithLifecycle()
  val trainingCheckpoints by viewModel.trainingCheckpoints.collectAsStateWithLifecycle()
  val installedPackages by viewModel.installedPackages.collectAsStateWithLifecycle()
  val storageBreakdown by viewModel.storageBreakdown.collectAsStateWithLifecycle()
  val events by viewModel.liveEvents.collectAsStateWithLifecycle()

  var showCreateProjectDialog by remember { mutableStateOf(false) }

  val activeProject = projects.firstOrNull { it.id == activeProjectId }
  val runningJobs = jobs.filter { it.status == JobStatus.RUNNING.name || it.status == JobStatus.QUEUED.name }
  val activeTrainingJobs = trainingJobs.filter { it.status == "RUNNING" || it.status == "PAUSED" || it.status == "QUEUED" }
  val packageSummary = installedPackages.take(4).joinToString { "${it.name} ${it.version}" }

  LazyColumn(
    modifier = Modifier
      .fillMaxSize()
      .testTag("home_screen"),
    contentPadding = PaddingValues(12.dp),
    verticalArrangement = Arrangement.spacedBy(10.dp),
  ) {
    // 1. Active Project & Runtime Status Overview
    item {
      StudioCard {
        SectionHeader(
          title = activeProject?.name ?: "ExecuLab X Studio",
          subtitle = activeProject?.description ?: "Universal Mobile AI Development Laboratory",
          icon = Icons.Outlined.Folder,
          trailing = {
            StatusPill(
              label = if (mcpState.running) "MCP :${mcpState.port}" else "MCP OFF",
              color = if (mcpState.running) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.error,
              onClick = { onNavigate("mcp") },
            )
          },
        )
        Text(
          "Workspace files: ${activeFiles.size} • Preferred backend: ${activeProject?.activeBackend ?: "auto"} • ${projects.size} project(s)",
          style = MaterialTheme.typography.labelSmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        FlowRow(
          horizontalArrangement = Arrangement.spacedBy(6.dp),
          verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
          StatusPill(
            label = "Python ${runtimeStatus.pythonVersion}",
            color = if (runtimeStatus.pythonReady) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.tertiary,
            onClick = { onNavigate("python") },
          )
          StatusPill(
            label = if (runtimeStatus.numpyAvailable) "NumPy ${runtimeStatus.numpyVersion}" else "NumPy Unavailable",
            color = if (runtimeStatus.numpyAvailable) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.error,
            onClick = { onNavigate("python") },
          )
          StatusPill(
            label = runtimeStatus.activeBackend,
            color = MaterialTheme.colorScheme.primary,
            onClick = { onNavigate("inference") },
          )
          StatusPill(
            label = "${installedPackages.size} Py pkgs",
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            onClick = { onNavigate("python") },
          )
        }
        if (packageSummary.isNotBlank()) {
          Text(
            "Packages: $packageSummary" + if (installedPackages.size > 4) " (+${installedPackages.size - 4} more)" else "",
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
          )
        }
      }
    }

    // 2. Quick Actions Hub (7 required actions)
    item {
      StudioCard {
        SectionHeader(
          title = "Quick Actions",
          subtitle = "Launch core AI engineering workflows",
          icon = Icons.Outlined.PlayArrow,
        )
        FlowRow(
          horizontalArrangement = Arrangement.spacedBy(6.dp),
          verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
          Button(
            onClick = { showCreateProjectDialog = true },
            modifier = Modifier.testTag("home_quick_create_project"),
          ) {
            Icon(Icons.Outlined.Add, contentDescription = "Create project", modifier = Modifier.size(16.dp))
            Text(" Create Project", style = MaterialTheme.typography.labelMedium)
          }
          OutlinedButton(
            onClick = onPickModelFile,
            modifier = Modifier.testTag("home_quick_import_model"),
          ) {
            Icon(Icons.Outlined.UploadFile, contentDescription = "Import model", modifier = Modifier.size(16.dp))
            Text(" Import Model", style = MaterialTheme.typography.labelMedium)
          }
          OutlinedButton(
            onClick = { onNavigate("python") },
            modifier = Modifier.testTag("home_quick_python"),
          ) {
            Icon(Icons.Outlined.Code, contentDescription = "Python workspace", modifier = Modifier.size(16.dp))
            Text(" Python Workspace", style = MaterialTheme.typography.labelMedium)
          }
          OutlinedButton(
            onClick = { onNavigate("datasets") },
            modifier = Modifier.testTag("home_quick_dataset"),
          ) {
            Icon(Icons.Outlined.Dataset, contentDescription = "Create dataset", modifier = Modifier.size(16.dp))
            Text(" Create Dataset", style = MaterialTheme.typography.labelMedium)
          }
          OutlinedButton(
            onClick = { onNavigate("inference") },
            modifier = Modifier.testTag("home_quick_inference"),
          ) {
            Icon(Icons.Outlined.PlayArrow, contentDescription = "Start inference", modifier = Modifier.size(16.dp))
            Text(" Start Inference", style = MaterialTheme.typography.labelMedium)
          }
          OutlinedButton(
            onClick = { onNavigate("training") },
            modifier = Modifier.testTag("home_quick_create_train_model"),
          ) {
            Icon(Icons.Outlined.ModelTraining, contentDescription = "Create and train model", modifier = Modifier.size(16.dp))
            Text(" Create & Train Model", style = MaterialTheme.typography.labelMedium)
          }
          OutlinedButton(
            onClick = { onNavigate("experiments") },
            modifier = Modifier.testTag("home_quick_experiment"),
          ) {
            Icon(Icons.Outlined.Science, contentDescription = "Run experiment", modifier = Modifier.size(16.dp))
            Text(" Run Experiment", style = MaterialTheme.typography.labelMedium)
          }
          OutlinedButton(
            onClick = { onNavigate("mcp") },
            modifier = Modifier.testTag("home_quick_mcp"),
          ) {
            Icon(Icons.Outlined.Hub, contentDescription = "Open MCP control center", modifier = Modifier.size(16.dp))
            Text(" MCP Control", style = MaterialTheme.typography.labelMedium)
          }
        }
      }
    }

    // 2b. Training Laboratory Overview
    item {
      StudioCard(
        borderColor = if (activeTrainingJobs.isNotEmpty()) MaterialTheme.colorScheme.secondary.copy(alpha = 0.7f)
        else MaterialTheme.colorScheme.outlineVariant,
      ) {
        SectionHeader(
          title = "Training Laboratory",
          subtitle = "${trainingModels.size} models • ${trainingJobs.size} runs • ${trainingCheckpoints.size} checkpoints",
          icon = Icons.Outlined.ModelTraining,
          trailing = {
            OutlinedButton(
              onClick = { onNavigate("training") },
              modifier = Modifier.testTag("home_open_training_btn"),
            ) {
              Text("Open Training Lab", style = MaterialTheme.typography.labelSmall)
            }
          },
        )
        if (activeTrainingJobs.isNotEmpty()) {
          activeTrainingJobs.forEach { tJob ->
            val progress = if (tJob.totalEpochs > 0) {
              (tJob.currentEpoch.toFloat() / tJob.totalEpochs.toFloat()).coerceIn(0f, 1f)
            } else 0f
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
              Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
              ) {
                Text(
                  "Running ${tJob.enginePath} (${tJob.currentEpoch}/${tJob.totalEpochs} ep) • loss ${"%.4f".format(tJob.trainLoss)}",
                  style = MaterialTheme.typography.bodySmall,
                  modifier = Modifier.weight(1f),
                  maxLines = 1,
                  overflow = TextOverflow.Ellipsis,
                )
                IconButton(
                  onClick = { viewModel.stopTrainingJob(tJob.id) },
                  modifier = Modifier.minimumInteractiveComponentSize(),
                ) {
                  Icon(Icons.Outlined.Cancel, contentDescription = "Stop training job", tint = MaterialTheme.colorScheme.error)
                }
              }
              LinearProgressIndicator(progress = { progress }, modifier = Modifier.fillMaxWidth())
            }
          }
        } else if (trainingJobs.isNotEmpty()) {
          val latest = trainingJobs.first()
          Text(
            "Last run: ${latest.status} (${latest.currentEpoch}/${latest.totalEpochs} ep) • trainLoss=${"%.4f".format(latest.trainLoss)} • valLoss=${"%.4f".format(latest.valLoss)} • valAcc=${"%.1f".format(latest.valAccuracy * 100)}%",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurface,
          )
        } else {
          Text(
            "No training runs yet. Create a trainable Burn/Kotlin or Python NumPy model (text, tabular, audio, image, video).",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
        trainingModels.take(3).forEach { tm ->
          Row(
            modifier = Modifier
              .fillMaxWidth()
              .clickable { onNavigate("training") },
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Text(
              "${tm.name} (${tm.architectureType} • ${tm.parameterCount} params)",
              style = MaterialTheme.typography.labelSmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
              modifier = Modifier.weight(1f),
              maxLines = 1,
              overflow = TextOverflow.Ellipsis,
            )
            StatusPill(
              label = tm.status,
              color = when (tm.status) {
                "EXPORTED" -> MaterialTheme.colorScheme.secondary
                "TRAINED" -> MaterialTheme.colorScheme.primary
                else -> MaterialTheme.colorScheme.tertiary
              },
            )
          }
        }
      }
    }

    // 3. Environment Metrics Grid (Models / Datasets / Experiments / Storage)
    item {
      Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
      ) {
        StudioCard(modifier = Modifier.weight(1f).clickable { onNavigate("models") }) {
          Text("Models", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
          Text("${models.size}", style = MaterialTheme.typography.headlineMedium, color = MaterialTheme.colorScheme.primary)
          Text(
            models.firstOrNull()?.name ?: "No models",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
          )
        }
        StudioCard(modifier = Modifier.weight(1f).clickable { onNavigate("datasets") }) {
          Text("Datasets", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
          Text("${datasets.size}", style = MaterialTheme.typography.headlineMedium, color = MaterialTheme.colorScheme.secondary)
          Text(
            datasets.firstOrNull()?.let { "${it.name} (${it.rowCount}r)" } ?: "No datasets",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
          )
        }
      }
    }

    item {
      Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
      ) {
        StudioCard(modifier = Modifier.weight(1f).clickable { onNavigate("experiments") }) {
          Text("Experiments", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
          Text("${experiments.size}", style = MaterialTheme.typography.headlineMedium, color = MaterialTheme.colorScheme.tertiary)
          Text(
            experiments.firstOrNull()?.name ?: "No runs recorded",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
          )
        }
        StudioCard(modifier = Modifier.weight(1f).clickable { onNavigate("settings") }) {
          Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            Icon(Icons.Outlined.Storage, contentDescription = "Storage", modifier = Modifier.size(14.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
            Text("Storage", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
          }
          Text(
            storageBreakdown?.let { formatBytes(it.totalBytes) } ?: "—",
            style = MaterialTheme.typography.headlineSmall,
            color = MaterialTheme.colorScheme.onSurface,
          )
          Text(
            storageBreakdown?.let { "Models ${formatBytes(it.modelsBytes)} • Proj ${formatBytes(it.projectsBytes)}" } ?: "Calculating...",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
          )
        }
      }
    }

    // 4. Hardware & Acceleration Telemetry
    hw?.let { hardware ->
      item {
        StudioCard {
          SectionHeader(
            title = "Hardware Telemetry",
            subtitle = "${hardware.deviceModel} • Android ${hardware.androidVersion} (API ${hardware.apiLevel})",
            icon = Icons.Outlined.DeveloperBoard,
            trailing = {
              OutlinedButton(onClick = { onNavigate("hardware") }) {
                Text("Diagnostics", style = MaterialTheme.typography.labelMedium)
              }
            },
          )
          Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
          ) {
            Text(
              "ABI: ${hardware.primaryAbi} (${hardware.cpuCores}c) • GPU: ${hardware.gpuRenderer}",
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onSurface,
              modifier = Modifier.weight(1f),
              maxLines = 1,
              overflow = TextOverflow.Ellipsis,
            )
            Text(
              if (hardware.vulkanSupported) "Vulkan ${hardware.vulkanVersionString}" else "Vulkan N/A",
              style = MaterialTheme.typography.labelMedium,
              color = if (hardware.vulkanSupported) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
          Text(
            "RAM: ${hardware.availableRamMb} MB free / ${hardware.totalRamMb} MB total" +
              (hardware.thermalReadings.firstOrNull()?.let { " • Thermal ${"%.1f".format(it.celsius)}°C" } ?: ""),
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
      }
    }

    // 5. Active Background Python / Inference / Benchmark Jobs
    if (runningJobs.isNotEmpty()) {
      item {
        StudioCard(borderColor = MaterialTheme.colorScheme.tertiary.copy(alpha = 0.6f)) {
          SectionHeader(title = "Active Jobs (${runningJobs.size})", icon = Icons.Outlined.Memory)
          runningJobs.forEach { job ->
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
              Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
              ) {
                Text("${job.title} (${job.source})", style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f), maxLines = 1, overflow = TextOverflow.Ellipsis)
                IconButton(
                  onClick = { viewModel.cancelJob(job.id) },
                  modifier = Modifier.minimumInteractiveComponentSize(),
                ) {
                  Icon(Icons.Outlined.Cancel, contentDescription = "Cancel job", tint = MaterialTheme.colorScheme.error)
                }
              }
              LinearProgressIndicator(progress = { job.progress.coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())
            }
          }
        }
      }
    }

    // 6. Recently Opened / Imported Models
    if (models.isNotEmpty()) {
      item {
        StudioCard {
          SectionHeader(
            title = "Recent Models",
            icon = Icons.Outlined.Memory,
            trailing = {
              OutlinedButton(onClick = { onNavigate("models") }) {
                Text("View All", style = MaterialTheme.typography.labelSmall)
              }
            },
          )
          models.take(3).forEach { m ->
            Row(
              modifier = Modifier
                .fillMaxWidth()
                .clickable { onNavigate("models") },
              horizontalArrangement = Arrangement.SpaceBetween,
              verticalAlignment = Alignment.CenterVertically,
            ) {
              Column(modifier = Modifier.weight(1f)) {
                Text(m.name, style = MaterialTheme.typography.titleSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text("${m.format} • ${formatBytes(m.fileSizeBytes)} • ${m.selectedBackend}", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
              }
              StatusPill(
                label = m.loadStatus,
                color = if (m.loadStatus == "LOADED") MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.onSurfaceVariant,
              )
            }
          }
        }
      }
    }

    // 7. Recent Experiments
    if (experiments.isNotEmpty()) {
      item {
        StudioCard {
          SectionHeader(
            title = "Recent Experiments",
            icon = Icons.Outlined.Science,
            trailing = {
              OutlinedButton(onClick = { onNavigate("experiments") }) {
                Text("Compare", style = MaterialTheme.typography.labelSmall)
              }
            },
          )
          experiments.take(3).forEach { exp ->
            Row(
              modifier = Modifier
                .fillMaxWidth()
                .clickable { onNavigate("experiments") },
              horizontalArrangement = Arrangement.SpaceBetween,
              verticalAlignment = Alignment.CenterVertically,
            ) {
              Column(modifier = Modifier.weight(1f)) {
                Text(exp.name, style = MaterialTheme.typography.titleSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text("${exp.backendActual} • ${"%.2f".format(exp.latencyMs)} ms", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
              }
              StatusPill(label = exp.status, color = MaterialTheme.colorScheme.primary)
            }
          }
        }
      }
    }

    // 8. Live Audit Events
    item {
      SectionHeader(
        title = "Live Event Stream",
        subtitle = "Synchronized UI / Python / MCP / Burn Compute audit log",
        icon = Icons.Outlined.Hub,
        trailing = {
          OutlinedButton(onClick = { viewModel.runNumpyDiagnostic() }, modifier = Modifier.testTag("run_numpy_diag_btn")) {
            Text("Verify NumPy", style = MaterialTheme.typography.labelSmall)
          }
        },
      )
    }

    if (events.isEmpty()) {
      item {
        EmptyStudioState(
          icon = Icons.Outlined.Hub,
          title = "No Events Logged Yet",
          hint = "Run a Python script, execute a model, or send an MCP request to observe live updates.",
        )
      }
    } else {
      items(events.take(15), key = { it.eventId }) { ev ->
        StudioCard {
          Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
          ) {
            StatusPill(
              label = ev.source.wireName.uppercase(),
              color = when (ev.source.wireName) {
                "mcp" -> MaterialTheme.colorScheme.primary
                "python" -> MaterialTheme.colorScheme.tertiary
                "ui" -> MaterialTheme.colorScheme.secondary
                else -> MaterialTheme.colorScheme.onSurfaceVariant
              },
            )
            Text(
              ev.type.name,
              style = MaterialTheme.typography.labelSmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
          Text(ev.summary, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurface)
        }
      }
    }

    item { Spacer(Modifier.height(16.dp)) }
  }

  if (showCreateProjectDialog) {
    SimpleCreateDialog(
      title = "Create AI Lab Project",
      label = "Project Name",
      initial = "Mobile Vision Lab",
      onDismiss = { showCreateProjectDialog = false },
      onConfirm = { name ->
        viewModel.createProject(name, "Created from Home Dashboard")
        showCreateProjectDialog = false
      },
    )
  }
}
