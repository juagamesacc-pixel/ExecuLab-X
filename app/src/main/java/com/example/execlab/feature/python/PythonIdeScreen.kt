package com.example.execlab.feature.python

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.BugReport
import androidx.compose.material.icons.outlined.Inventory2
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Save
import androidx.compose.material.icons.outlined.ShowChart
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SmallFloatingActionButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.execlab.feature.workspace.EmptyStudioState
import com.example.execlab.feature.workspace.ExecuLabViewModel
import com.example.execlab.feature.workspace.PythonChartCanvas
import com.example.execlab.feature.workspace.PythonSyntaxTransformation
import com.example.execlab.feature.workspace.SimpleCreateDialog
import com.example.execlab.feature.workspace.StatusPill
import com.example.execlab.feature.workspace.StudioCard
import com.example.ui.theme.MonoFontFamily

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun PythonIdeScreen(viewModel: ExecuLabViewModel) {
  val files by viewModel.activeFiles.collectAsStateWithLifecycle()
  val selectedPath by viewModel.selectedFilePath.collectAsStateWithLifecycle()
  val editorText by viewModel.editorText.collectAsStateWithLifecycle()
  val consoleText by viewModel.lastPythonConsole.collectAsStateWithLifecycle()
  val charts by viewModel.lastPythonCharts.collectAsStateWithLifecycle()
  val isRunning by viewModel.isPythonRunning.collectAsStateWithLifecycle()
  val runtimeStatus by viewModel.runtimeStatus.collectAsStateWithLifecycle()
  val sessions by viewModel.pythonSessions.collectAsStateWithLifecycle()
  val installedPackages by viewModel.installedPackages.collectAsStateWithLifecycle()
  val history by viewModel.pythonHistory.collectAsStateWithLifecycle()

  var activeTab by remember { mutableStateOf("ide") } // ide | charts | packages | history
  var sessionInput by remember { mutableStateOf("default_lab") }
  var usePersistentSession by remember { mutableStateOf(true) }
  var consoleExpanded by remember { mutableStateOf(true) }
  var pkgTestName by remember { mutableStateOf("numpy") }
  var showNewScriptDialog by remember { mutableStateOf(false) }

  val pythonFiles = files.filter { !it.isDirectory && it.name.endsWith(".py") }

  Column(
    modifier = Modifier
      .fillMaxSize()
      .padding(10.dp)
      .testTag("python_ide_screen"),
    verticalArrangement = Arrangement.spacedBy(8.dp),
  ) {
    // Runtime Status & Mode Tabs
    Row(
      modifier = Modifier
        .fillMaxWidth()
        .horizontalScroll(rememberScrollState()),
      horizontalArrangement = Arrangement.spacedBy(6.dp),
      verticalAlignment = Alignment.CenterVertically,
    ) {
      StatusPill(
        label = "CPython ${runtimeStatus.pythonVersion}",
        color = if (runtimeStatus.pythonReady) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.tertiary,
      )
      StatusPill(
        label = "NumPy ${runtimeStatus.numpyVersion}",
        color = if (runtimeStatus.numpyAvailable) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.error,
      )
      FilterChip(selected = activeTab == "ide", onClick = { activeTab = "ide" }, label = { Text("Editor") })
      FilterChip(selected = activeTab == "charts", onClick = { activeTab = "charts" }, label = { Text("Charts (${charts.size})") })
      FilterChip(selected = activeTab == "packages", onClick = { activeTab = "packages" }, label = { Text("Packages") })
      FilterChip(selected = activeTab == "history", onClick = { activeTab = "history" }, label = { Text("History (${history.size})") })
    }

    if (isRunning) {
      LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
    }

    when (activeTab) {
      "ide" -> {
        // Script tabs + New Script button
        Row(
          modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState()),
          horizontalArrangement = Arrangement.spacedBy(6.dp),
          verticalAlignment = Alignment.CenterVertically,
        ) {
          OutlinedButton(
            onClick = { showNewScriptDialog = true },
            modifier = Modifier.testTag("new_python_script_btn"),
          ) {
            Icon(Icons.Outlined.Add, contentDescription = "New Python script", modifier = Modifier.size(14.dp))
            Text(" New", style = MaterialTheme.typography.labelSmall)
          }
          pythonFiles.forEach { f ->
            FilterChip(
              selected = f.relativePath == selectedPath,
              onClick = { viewModel.openFile(f.relativePath) },
              label = { Text(f.name, style = MaterialTheme.typography.labelMedium) },
            )
          }
        }

        // Session & Run Controls
        Row(
          modifier = Modifier.fillMaxWidth(),
          horizontalArrangement = Arrangement.spacedBy(6.dp),
          verticalAlignment = Alignment.CenterVertically,
        ) {
          FilterChip(
            selected = usePersistentSession,
            onClick = { usePersistentSession = !usePersistentSession },
            label = { Text(if (usePersistentSession) "Session: $sessionInput" else "One-shot", style = MaterialTheme.typography.labelSmall) },
          )
          if (usePersistentSession) {
            OutlinedButton(onClick = { viewModel.resetPythonSession(sessionInput) }) {
              Icon(Icons.Outlined.Refresh, contentDescription = "Reset session", modifier = Modifier.size(14.dp))
              Text(" Reset", style = MaterialTheme.typography.labelSmall)
            }
          }
          Spacer(Modifier.weight(1f))
          OutlinedButton(onClick = { viewModel.saveActiveFile() }, enabled = selectedPath != null) {
            Icon(Icons.Outlined.Save, contentDescription = "Save", modifier = Modifier.size(15.dp))
          }
          if (isRunning) {
            Button(
              onClick = { viewModel.cancelActivePython() },
              colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error),
              modifier = Modifier.testTag("stop_python_btn"),
            ) {
              Icon(Icons.Outlined.Stop, contentDescription = "Stop", modifier = Modifier.size(16.dp))
              Text(" Stop", style = MaterialTheme.typography.labelMedium)
            }
          } else {
            Button(
              onClick = {
                viewModel.runPythonCode(
                  code = editorText.ifBlank { "import numpy as np\nimport execlab\nvals = np.sin(np.linspace(0, 6.28, 16))\nprint('Mean:', float(vals.mean()))\nexeclab.app.plot('Sine Wave', vals.tolist(), kind='line')\n" },
                  sessionId = if (usePersistentSession) sessionInput else null,
                )
              },
              modifier = Modifier.testTag("run_python_btn"),
            ) {
              Icon(Icons.Outlined.PlayArrow, contentDescription = "Run Python", modifier = Modifier.size(16.dp))
              Text(" Run", style = MaterialTheme.typography.labelMedium)
            }
          }
        }

        // Mobile quick-symbol / indent bar
        Row(
          modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState()),
          horizontalArrangement = Arrangement.spacedBy(4.dp),
        ) {
          listOf("    ", "()", "[]", ":", "=", "#", "np.", "execlab.").forEach { sym ->
            SmallFloatingActionButton(
              onClick = { viewModel.updateEditorText(editorText + sym) },
              containerColor = MaterialTheme.colorScheme.surfaceVariant,
              contentColor = MaterialTheme.colorScheme.primary,
            ) {
              Text(if (sym == "    ") "TAB" else sym, style = MaterialTheme.typography.labelMedium, modifier = Modifier.padding(horizontal = 6.dp))
            }
          }
        }

        // Code Editor
        BasicTextField(
          value = editorText,
          onValueChange = { viewModel.updateEditorText(it) },
          textStyle = TextStyle(
            fontFamily = MonoFontFamily,
            fontSize = 12.sp,
            lineHeight = 18.sp,
            color = MaterialTheme.colorScheme.onSurface,
          ),
          cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
          visualTransformation = PythonSyntaxTransformation(
            keywordColor = MaterialTheme.colorScheme.primary,
            stringColor = MaterialTheme.colorScheme.secondary,
            commentColor = MaterialTheme.colorScheme.onSurfaceVariant,
            numberColor = MaterialTheme.colorScheme.tertiary,
            builtinColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.8f),
          ),
          modifier = Modifier
            .weight(if (consoleExpanded) 0.55f else 0.88f)
            .fillMaxWidth()
            .background(MaterialTheme.colorScheme.surface, MaterialTheme.shapes.small)
            .border(1.dp, MaterialTheme.colorScheme.outline, MaterialTheme.shapes.small)
            .padding(10.dp)
            .verticalScroll(rememberScrollState())
            .testTag("python_code_editor"),
        )

        // Expandable Live Console
        StudioCard(
          modifier = Modifier
            .weight(if (consoleExpanded) 0.45f else 0.12f)
            .fillMaxWidth(),
        ) {
          Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Text(
              if (isRunning) "CPython Live Stream..." else "CPython Console",
              style = MaterialTheme.typography.labelMedium,
              color = MaterialTheme.colorScheme.primary,
            )
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              OutlinedButton(onClick = { viewModel.runNumpyDiagnostic() }) {
                Icon(Icons.Outlined.BugReport, contentDescription = "NumPy diagnostic", modifier = Modifier.size(14.dp))
                Text(" NumPy Diag", style = MaterialTheme.typography.labelSmall)
              }
              OutlinedButton(onClick = { consoleExpanded = !consoleExpanded }) {
                Text(if (consoleExpanded) "Collapse" else "Expand", style = MaterialTheme.typography.labelSmall)
              }
            }
          }
          if (consoleExpanded) {
            Text(
              text = consoleText.ifBlank { "Run a Python script or NumPy diagnostic to view live stdout / stderr / tracebacks." },
              style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurface),
              modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .testTag("python_console_output"),
            )
          }
        }
      }

      "charts" -> {
        Column(
          modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState()),
          verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
          if (charts.isEmpty()) {
            EmptyStudioState(
              icon = Icons.Outlined.ShowChart,
              title = "No Python Charts Emitted Yet",
              hint = "Call execlab.app.plot('Loss', [0.8, 0.5, 0.3], kind='line') or execlab.app.chart(..., kind='bar') from any Python script.",
            )
            Button(
              onClick = {
                viewModel.runPythonCode(
                  "import numpy as np\nimport execlab\nx = np.linspace(0, 2*np.pi, 24)\nexeclab.app.plot('NumPy Sin(x)', np.sin(x).tolist(), kind='line')\nexeclab.app.chart('Class Probabilities', [0.12, 0.74, 0.09, 0.05], labels=['cat','dog','bird','fish'], kind='bar')\nprint('Generated 2 visual charts')\n"
                )
              },
              modifier = Modifier.fillMaxWidth(),
            ) {
              Text("Run Sample NumPy Chart Script")
            }
          } else {
            charts.forEach { chart ->
              PythonChartCanvas(
                title = chart.title,
                kind = chart.kind,
                values = chart.values,
                labels = chart.labels,
              )
            }
          }
        }
      }

      "packages" -> {
        Column(
          modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState()),
          verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
          StudioCard {
            Text("Package Import Test & Compatibility Inspector", style = MaterialTheme.typography.titleSmall)
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
              OutlinedTextField(
                value = pkgTestName,
                onValueChange = { pkgTestName = it },
                label = { Text("Module name") },
                singleLine = true,
                modifier = Modifier.weight(1f),
              )
              Button(onClick = { viewModel.testPythonPackage(pkgTestName) }) {
                Text("Test Import")
              }
            }
          }
          StudioCard {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              Icon(Icons.Outlined.Inventory2, contentDescription = "Installed packages", modifier = Modifier.size(16.dp), tint = MaterialTheme.colorScheme.primary)
              Text("Installed Distributions (${installedPackages.size})", style = MaterialTheme.typography.titleSmall)
            }
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
              installedPackages.forEach { pkg ->
                StatusPill(label = "${pkg.name}==${pkg.version}", color = MaterialTheme.colorScheme.secondary)
              }
            }
          }
          viewModel.getCuratedPackages().forEach { cp ->
            StudioCard {
              Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text(cp.name, style = MaterialTheme.typography.titleSmall)
                StatusPill(label = cp.wheelType, color = if (cp.installedByDefault) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.onSurfaceVariant)
              }
              Text("${cp.category} • ${cp.pythonCompatibility} • ${cp.abiCompatibility}", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
              Text(cp.notes, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
          }
        }
      }

      else -> {
        Column(
          modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState()),
          verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
          if (sessions.isNotEmpty()) {
            StudioCard {
              Text("Active Persistent Sessions (${sessions.size})", style = MaterialTheme.typography.titleSmall)
              sessions.forEach { s ->
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                  Text("${s.name} (${s.variablesCount} vars • ${s.status})", style = MaterialTheme.typography.bodySmall)
                  OutlinedButton(onClick = { viewModel.resetPythonSession(s.id) }) {
                    Text("Reset", style = MaterialTheme.typography.labelSmall)
                  }
                }
              }
            }
          }
          if (history.isEmpty()) {
            EmptyStudioState(
              icon = Icons.Outlined.PlayArrow,
              title = "No Python Executions Recorded",
              hint = "Run scripts in the Editor tab to track exit codes, changed files, and durations.",
            )
          } else {
            history.forEach { h ->
              StudioCard {
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                  StatusPill(label = "exit=${h.exitCode}", color = if (h.exitCode == 0) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.error)
                  Text("${"%.1f".format(h.durationMs)} ms • ${h.changedFiles.size} file(s) changed", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                if (h.stdout.isNotBlank()) {
                  Text(h.stdout.take(400), style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp))
                }
                if (h.traceback.isNotBlank()) {
                  Text(h.traceback.take(400), style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp, color = MaterialTheme.colorScheme.error))
                }
              }
            }
          }
        }
      }
    }
  }

  if (showNewScriptDialog) {
    SimpleCreateDialog(
      title = "Create Python Script",
      label = "Relative script path",
      initial = "scripts/analysis_${pythonFiles.size + 1}.py",
      onDismiss = { showNewScriptDialog = false },
      onConfirm = { rel ->
        viewModel.createWorkspaceFile(
          rel,
          "# ExecuLab X Python Script\nimport numpy as np\nimport execlab\n\nprint('Running', '${rel}')\n",
        )
        showNewScriptDialog = false
      },
    )
  }
}
