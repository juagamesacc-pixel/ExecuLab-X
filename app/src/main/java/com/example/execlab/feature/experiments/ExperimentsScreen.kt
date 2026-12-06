package com.example.execlab.feature.experiments

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.AutoMode
import androidx.compose.material.icons.outlined.Cancel
import androidx.compose.material.icons.outlined.CompareArrows
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.Download
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Replay
import androidx.compose.material.icons.outlined.Science
import androidx.compose.material.icons.outlined.Visibility
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.JobStatus
import com.example.execlab.core.database.ExperimentEntity
import com.example.execlab.feature.workspace.EmptyStudioState
import com.example.execlab.feature.workspace.ExecuLabViewModel
import com.example.execlab.feature.workspace.SectionHeader
import com.example.execlab.feature.workspace.StatusPill
import com.example.execlab.feature.workspace.StudioCard
import com.example.ui.theme.MonoFontFamily

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ExperimentsScreen(viewModel: ExecuLabViewModel) {
  val experiments by viewModel.experiments.collectAsStateWithLifecycle()
  val models by viewModel.models.collectAsStateWithLifecycle()
  val datasets by viewModel.datasets.collectAsStateWithLifecycle()
  val files by viewModel.activeFiles.collectAsStateWithLifecycle()
  val jobs by viewModel.jobs.collectAsStateWithLifecycle()

  var activeTab by remember { mutableStateOf("lab") } // lab | workflows | history
  val pythonScripts = remember(files) { files.filter { !it.isDirectory && it.relativePath.endsWith(".py") } }

  // Structured Experiment Builder state
  var expName by remember { mutableStateOf("exp_run_${experiments.size + 1}") }
  var selectedModelId by remember { mutableStateOf<String?>(null) }
  var selectedDatasetId by remember { mutableStateOf<String?>(null) }
  var selectedScriptPath by remember { mutableStateOf<String?>(null) }
  var inlineCode by remember {
    mutableStateOf(
      "import numpy as np\nimport execlab\nx = np.linspace(0, 1, 12, dtype=np.float32)\nprint('mean:', float(x.mean()), 'std:', float(x.std()))"
    )
  }
  var parametersJson by remember { mutableStateOf("""{"epochs":1,"batch_size":8,"normalize":true}""") }
  var selectedBackend by remember { mutableStateOf(BackendType.AUTO) }
  var notes by remember { mutableStateOf("") }

  // Workflows state
  var wfName by remember { mutableStateOf("NumPy_Pipeline") }
  var wfCode by remember {
    mutableStateOf(
      "import numpy as np\nimport execlab\nx = np.linspace(0, 1, 16, dtype=np.float32).reshape(4, 4)\nexeclab.tensors.save_array('wf_matrix', x)\nprint('Workflow matrix mean:', float(x.mean()))"
    )
  }

  // History filter & inspect / compare state
  var historyQuery by remember { mutableStateOf("") }
  val selectedCompareIds = remember { mutableStateListOf<String>() }
  var compareSummary by remember { mutableStateOf<String?>(null) }
  var inspectedExperiment by remember { mutableStateOf<ExperimentEntity?>(null) }

  val filteredExperiments = remember(experiments, historyQuery) {
    val q = historyQuery.trim().lowercase()
    if (q.isEmpty()) experiments
    else experiments.filter {
      it.name.lowercase().contains(q) ||
        it.backendActual.lowercase().contains(q) ||
        it.notes.lowercase().contains(q)
    }
  }

  LazyColumn(
    modifier = Modifier
      .fillMaxSize()
      .testTag("experiments_screen"),
    contentPadding = PaddingValues(12.dp),
    verticalArrangement = Arrangement.spacedBy(10.dp),
  ) {
    item {
      StudioCard {
        SectionHeader(
          title = "Experiments & Reproducibility Lab",
          subtitle = "Link models, datasets, Python scripts, parameters & runtime telemetry",
          icon = Icons.Outlined.Science,
        )
        Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          FilterChip(selected = activeTab == "lab", onClick = { activeTab = "lab" }, label = { Text("Run Experiment") })
          FilterChip(selected = activeTab == "workflows", onClick = { activeTab = "workflows" }, label = { Text("Workflows & Jobs (${jobs.size})") })
          FilterChip(selected = activeTab == "history", onClick = { activeTab = "history" }, label = { Text("History (${experiments.size})") })
        }
      }
    }

    when (activeTab) {
      "lab" -> {
        item {
          StudioCard {
            OutlinedTextField(
              value = expName,
              onValueChange = { expName = it },
              label = { Text("Experiment Name") },
              singleLine = true,
              modifier = Modifier.fillMaxWidth().testTag("exp_name_input"),
            )

            Text("Model (Optional)", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary)
            Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              FilterChip(selected = selectedModelId == null, onClick = { selectedModelId = null }, label = { Text("None") })
              models.forEach { m ->
                FilterChip(
                  selected = selectedModelId == m.id,
                  onClick = { selectedModelId = m.id },
                  label = { Text("${m.name} (${m.format})") },
                )
              }
            }

            Text("Dataset (Optional)", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary)
            Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              FilterChip(selected = selectedDatasetId == null, onClick = { selectedDatasetId = null }, label = { Text("None") })
              datasets.forEach { d ->
                FilterChip(
                  selected = selectedDatasetId == d.id,
                  onClick = { selectedDatasetId = d.id },
                  label = { Text("${d.name} (${d.rowCount}r)") },
                )
              }
            }

            Text("Workspace Python Script (or inline below)", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary)
            Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              FilterChip(selected = selectedScriptPath == null, onClick = { selectedScriptPath = null }, label = { Text("Inline Snippet") })
              pythonScripts.forEach { f ->
                FilterChip(
                  selected = selectedScriptPath == f.relativePath,
                  onClick = { selectedScriptPath = f.relativePath },
                  label = { Text(f.relativePath) },
                )
              }
            }

            if (selectedScriptPath == null) {
              OutlinedTextField(
                value = inlineCode,
                onValueChange = { inlineCode = it },
                label = { Text("Python Evaluation / Experiment Code") },
                minLines = 3,
                maxLines = 6,
                textStyle = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp),
                modifier = Modifier.fillMaxWidth(),
              )
            }

            Text("Target Backend", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              listOf(BackendType.AUTO, BackendType.XNNPACK, BackendType.VULKAN, BackendType.CPU_REFERENCE).forEach { b ->
                FilterChip(
                  selected = selectedBackend == b,
                  onClick = { selectedBackend = b },
                  label = { Text(b.displayName) },
                )
              }
            }

            OutlinedTextField(
              value = parametersJson,
              onValueChange = { parametersJson = it },
              label = { Text("Parameters (JSON)") },
              singleLine = true,
              textStyle = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp),
              modifier = Modifier.fillMaxWidth(),
            )
            OutlinedTextField(
              value = notes,
              onValueChange = { notes = it },
              label = { Text("Notes / Hypothesis") },
              singleLine = true,
              modifier = Modifier.fillMaxWidth(),
            )
            Button(
              onClick = {
                viewModel.runStructuredExperiment(
                  name = expName,
                  modelId = selectedModelId,
                  datasetId = selectedDatasetId,
                  scriptPath = selectedScriptPath,
                  inlineCode = if (selectedScriptPath == null) inlineCode else null,
                  parametersJson = parametersJson,
                  backend = selectedBackend,
                  notes = notes,
                )
                activeTab = "history"
              },
              enabled = expName.isNotBlank(),
              modifier = Modifier.fillMaxWidth().testTag("run_structured_exp_btn"),
            ) {
              Icon(Icons.Outlined.PlayArrow, contentDescription = "Run experiment", modifier = Modifier.size(16.dp))
              Text(" Create & Run Experiment", style = MaterialTheme.typography.labelMedium)
            }
          }
        }
      }

      "workflows" -> {
        item {
          StudioCard {
            SectionHeader(
              title = "Automation Workflows",
              subtitle = "Observable, cancellable multi-step Python + NumPy + Experiment pipelines",
              icon = Icons.Outlined.AutoMode,
            )
            OutlinedTextField(
              value = wfName,
              onValueChange = { wfName = it },
              label = { Text("Workflow Name") },
              singleLine = true,
              modifier = Modifier.fillMaxWidth(),
            )
            OutlinedTextField(
              value = wfCode,
              onValueChange = { wfCode = it },
              label = { Text("Python Step Code") },
              minLines = 3,
              maxLines = 6,
              textStyle = TextStyle(fontFamily = MonoFontFamily, fontSize = 12.sp),
              modifier = Modifier.fillMaxWidth(),
            )
            Button(
              onClick = { viewModel.runAutomationWorkflow(wfName, wfCode, "auto") },
              modifier = Modifier.fillMaxWidth().testTag("run_workflow_btn"),
            ) {
              Icon(Icons.Outlined.PlayArrow, contentDescription = "Run workflow", modifier = Modifier.size(16.dp))
              Text(" Run Observable Workflow", style = MaterialTheme.typography.labelMedium)
            }
          }
        }

        if (jobs.isNotEmpty()) {
          item {
            StudioCard {
              SectionHeader(title = "Unified Job Queue (${jobs.size})")
              jobs.take(8).forEach { j ->
                Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                  Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                    Text("${j.title} [${j.source}]", style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f), maxLines = 1, overflow = TextOverflow.Ellipsis)
                    StatusPill(
                      label = j.status,
                      color = when (j.status) {
                        JobStatus.COMPLETED.name -> MaterialTheme.colorScheme.secondary
                        JobStatus.FAILED.name, JobStatus.TIMED_OUT.name -> MaterialTheme.colorScheme.error
                        else -> MaterialTheme.colorScheme.tertiary
                      },
                    )
                    if (j.status == JobStatus.RUNNING.name || j.status == JobStatus.QUEUED.name) {
                      IconButton(onClick = { viewModel.cancelJob(j.id) }, modifier = Modifier.minimumInteractiveComponentSize()) {
                        Icon(Icons.Outlined.Cancel, contentDescription = "Cancel job", tint = MaterialTheme.colorScheme.error)
                      }
                    }
                  }
                  LinearProgressIndicator(progress = { j.progress.coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())
                }
              }
            }
          }
        }
      }

      else -> {
        item {
          StudioCard {
            OutlinedTextField(
              value = historyQuery,
              onValueChange = { historyQuery = it },
              label = { Text("Filter experiments by name, backend, or notes...") },
              singleLine = true,
              modifier = Modifier.fillMaxWidth(),
            )
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
              Text("Selected for compare: ${selectedCompareIds.size}/2", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
              Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                if (selectedCompareIds.size == 2) {
                  Button(onClick = {
                    val a = experiments.firstOrNull { it.id == selectedCompareIds[0] }
                    val b = experiments.firstOrNull { it.id == selectedCompareIds[1] }
                    if (a != null && b != null) {
                      compareSummary = viewModel.registry.experimentService.compareExperiments(a, b).toString(2)
                    }
                  }) {
                    Icon(Icons.Outlined.CompareArrows, contentDescription = "Compare", modifier = Modifier.size(15.dp))
                    Text(" Compare", style = MaterialTheme.typography.labelSmall)
                  }
                } else if (experiments.size >= 2) {
                  OutlinedButton(onClick = {
                    compareSummary = viewModel.registry.experimentService.compareExperiments(experiments[0], experiments[1]).toString(2)
                  }) {
                    Icon(Icons.Outlined.CompareArrows, contentDescription = "Compare top 2", modifier = Modifier.size(15.dp))
                    Text(" Compare Top 2", style = MaterialTheme.typography.labelSmall)
                  }
                }
              }
            }
          }
        }

        compareSummary?.let { summary ->
          item {
            StudioCard(borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.6f)) {
              SectionHeader(title = "Experiment Comparison", trailing = {
                TextButton(onClick = { compareSummary = null }) { Text("Close") }
              })
              Text(summary, style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp))
            }
          }
        }

        if (filteredExperiments.isEmpty()) {
          item {
            EmptyStudioState(
              icon = Icons.Outlined.Science,
              title = "No Experiments Found",
              hint = "Run inference, execute `execlab.experiments.save(...)` / `execlab.experiments.run(...)`, or use the Run Experiment tab.",
            )
          }
        }

        items(filteredExperiments, key = { it.id }) { e ->
          val isCheckedForCompare = selectedCompareIds.contains(e.id)
          StudioCard(
            borderColor = if (isCheckedForCompare) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant,
          ) {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
              Column(modifier = Modifier.weight(1f)) {
                Text(e.name, style = MaterialTheme.typography.titleMedium)
                Text("${e.backendActual} • ${"%.2f".format(e.latencyMs)} ms • by ${e.createdBy}", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
              }
              StatusPill(
                label = e.status,
                color = if (e.status == "COMPLETED") MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.error,
              )
            }
            if (!e.datasetId.isNullOrBlank() || !e.modelId.isNullOrBlank() || !e.scriptPath.isNullOrBlank()) {
              Text(
                listOfNotNull(
                  e.modelId?.let { "model=$it" },
                  e.datasetId?.let { "dataset=$it" },
                  e.scriptPath?.let { "script=$it" },
                ).joinToString(" • "),
                style = TextStyle(fontFamily = MonoFontFamily, fontSize = 10.sp, color = MaterialTheme.colorScheme.onSurfaceVariant),
              )
            }
            if (e.notes.isNotBlank()) {
              Text(e.notes, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Text("Metrics: ${e.metricsJson}", style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp, color = MaterialTheme.colorScheme.primary))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
              OutlinedButton(onClick = { inspectedExperiment = e }) {
                Icon(Icons.Outlined.Visibility, contentDescription = "Inspect", modifier = Modifier.size(14.dp))
                Text(" Inspect", style = MaterialTheme.typography.labelSmall)
              }
              FilterChip(
                selected = isCheckedForCompare,
                onClick = {
                  if (isCheckedForCompare) selectedCompareIds.remove(e.id)
                  else {
                    if (selectedCompareIds.size >= 2) selectedCompareIds.removeAt(0)
                    selectedCompareIds.add(e.id)
                  }
                },
                label = { Text(if (isCheckedForCompare) "Selected" else "Compare", style = MaterialTheme.typography.labelSmall) },
              )
              OutlinedButton(onClick = { viewModel.replayExperiment(e.id) }) {
                Icon(Icons.Outlined.Replay, contentDescription = "Replay", modifier = Modifier.size(14.dp))
                Text(" Replay", style = MaterialTheme.typography.labelSmall)
              }
              OutlinedButton(onClick = { viewModel.exportExperimentToWorkspace(e.id) }) {
                Icon(Icons.Outlined.Download, contentDescription = "Export", modifier = Modifier.size(14.dp))
                Text(" Export", style = MaterialTheme.typography.labelSmall)
              }
              IconButton(onClick = { viewModel.deleteExperiment(e.id) }, modifier = Modifier.minimumInteractiveComponentSize()) {
                Icon(Icons.Outlined.Delete, contentDescription = "Delete experiment", tint = MaterialTheme.colorScheme.error)
              }
            }
          }
        }
      }
    }
  }

  inspectedExperiment?.let { exp ->
    AlertDialog(
      onDismissRequest = { inspectedExperiment = null },
      title = { Text("Experiment: ${exp.name}") },
      text = {
        Column(
          modifier = Modifier.fillMaxWidth(),
          verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
          Text("ID: ${exp.id} | Status: ${exp.status} | Backend: ${exp.backendActual}", style = MaterialTheme.typography.labelSmall)
          CodeBlockSection("Config", exp.configJson)
          CodeBlockSection("Parameters", exp.parametersJson)
          CodeBlockSection("Metrics", exp.metricsJson)
          CodeBlockSection("Runtime Info", exp.runtimeInfoJson)
          if (exp.logsText.isNotBlank()) {
            CodeBlockSection("Execution Logs", exp.logsText)
          }
        }
      },
      confirmButton = {
        Button(onClick = {
          viewModel.exportExperimentToWorkspace(exp.id)
          inspectedExperiment = null
        }) { Text("Export JSON") }
      },
      dismissButton = {
        TextButton(onClick = { inspectedExperiment = null }) { Text("Close") }
      },
    )
  }
}

@Composable
private fun CodeBlockSection(title: String, body: String) {
  Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
    Text(title, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary)
    Text(
      body.ifBlank { "{}" },
      style = TextStyle(fontFamily = MonoFontFamily, fontSize = 10.sp),
      modifier = Modifier
        .fillMaxWidth()
        .background(MaterialTheme.colorScheme.surface, MaterialTheme.shapes.small)
        .border(1.dp, MaterialTheme.colorScheme.outlineVariant, MaterialTheme.shapes.small)
        .padding(6.dp),
    )
  }
}
