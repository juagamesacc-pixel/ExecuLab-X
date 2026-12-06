package com.example.execlab.feature.datasets

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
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
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.Code
import androidx.compose.material.icons.outlined.Dataset
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.Download
import androidx.compose.material.icons.outlined.Edit
import androidx.compose.material.icons.outlined.FileOpen
import androidx.compose.material.icons.outlined.Image
import androidx.compose.material.icons.outlined.Save
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material.icons.outlined.Sensors
import androidx.compose.material.icons.outlined.TableChart
import androidx.compose.material.icons.outlined.TextFields
import androidx.compose.material.icons.outlined.Videocam
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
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
import com.example.execlab.feature.workspace.EmptyStudioState
import com.example.execlab.feature.workspace.ExecuLabViewModel
import com.example.execlab.feature.workspace.SectionHeader
import com.example.execlab.feature.workspace.StatusPill
import com.example.execlab.feature.workspace.StudioCard
import com.example.execlab.multimodal.LiveStreamCapturePanel
import com.example.ui.theme.MonoFontFamily

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun DatasetsScreen(
  viewModel: ExecuLabViewModel,
  onPickDatasetFile: () -> Unit,
  onOpenInPython: (() -> Unit)? = null,
) {
  val datasets by viewModel.datasets.collectAsStateWithLifecycle()
  val preview by viewModel.datasetPreview.collectAsStateWithLifecycle()

  var showCreateDialog by remember { mutableStateOf(false) }
  var editingRowIndex by remember { mutableIntStateOf(-1) }
  var showAddRowDialog by remember { mutableStateOf(false) }
  var searchQuery by remember { mutableStateOf("") }
  var pageOffset by remember { mutableIntStateOf(0) }

  // Editable buffer synced from active dataset preview
  val editableRows = remember(preview?.datasetId, preview?.totalRows, preview?.offset, searchQuery) {
    mutableStateListOf<List<String>>().apply {
      preview?.rows?.let { addAll(it) }
    }
  }
  var hasUnsavedRowEdits by remember(preview?.datasetId) { mutableStateOf(false) }

  // Multimodal builder state
  var showMultimodalLab by remember { mutableStateOf(true) }
  var textCorpusName by remember { mutableStateOf("text_intent_corpus") }
  var textCorpusLines by remember {
    mutableStateOf(
      "positive|Burn Vulkan GPU acceleration executes fast on mobile\n" +
        "positive|Rust tensor kernel compiled cleanly for arm64\n" +
        "negative|Kernel compile timed out without shader cache\n" +
        "negative|Out of memory error during large batch allocation\n" +
        "question|How do I switch between Vulkan and XNNPACK?\n" +
        "question|Which dataset columns are mapped to labels?"
    )
  }
  var multimodalDim by remember { mutableIntStateOf(16) }
  var mediaDatasetName by remember { mutableStateOf("multimodal_stream_data") }
  var mediaSampleLabel by remember { mutableStateOf("sample") }
  var captureLiveToDataset by remember { mutableStateOf(false) }

  val imageSamplePicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri: Uri? ->
    if (uri != null) {
      viewModel.importImageDatasetSample(uri, mediaSampleLabel, mediaDatasetName, multimodalDim)
    }
  }
  val videoSamplePicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri: Uri? ->
    if (uri != null) {
      viewModel.importVideoDatasetSamples(uri, mediaSampleLabel, mediaDatasetName, multimodalDim)
    }
  }

  LazyColumn(
    modifier = Modifier
      .fillMaxSize()
      .testTag("datasets_screen"),
    contentPadding = PaddingValues(12.dp),
    verticalArrangement = Arrangement.spacedBy(10.dp),
  ) {
    item {
      StudioCard {
        SectionHeader(
          title = "Dataset Studio & Preprocessing",
          subtitle = "Create, import (CSV, JSON, JSONL, TXT, NPY, NPZ), inspect, edit rows, label columns & split",
          icon = Icons.Outlined.Dataset,
        )
        FlowRow(
          modifier = Modifier.fillMaxWidth(),
          horizontalArrangement = Arrangement.spacedBy(8.dp),
          verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
          Button(
            onClick = { showCreateDialog = true },
            modifier = Modifier.testTag("create_dataset_btn"),
          ) {
            Icon(Icons.Outlined.Add, contentDescription = "Create dataset", modifier = Modifier.size(16.dp))
            Text(" Create", style = MaterialTheme.typography.labelMedium)
          }
          OutlinedButton(
            onClick = onPickDatasetFile,
            modifier = Modifier.testTag("import_dataset_btn"),
          ) {
            Icon(Icons.Outlined.FileOpen, contentDescription = "Import dataset", modifier = Modifier.size(16.dp))
            Text(" Import File", style = MaterialTheme.typography.labelMedium)
          }
          OutlinedButton(
            onClick = { viewModel.generateSampleCsvDataset("signal_wave_${datasets.size + 1}") },
            modifier = Modifier.testTag("gen_dataset_btn"),
          ) {
            Icon(Icons.Outlined.TableChart, contentDescription = "Generate CSV", modifier = Modifier.size(16.dp))
            Text(" Sample CSV", style = MaterialTheme.typography.labelMedium)
          }
          OutlinedButton(
            onClick = { showMultimodalLab = !showMultimodalLab },
            modifier = Modifier.testTag("toggle_multimodal_lab_btn"),
          ) {
            Icon(Icons.Outlined.Sensors, contentDescription = "Toggle multimodal lab", modifier = Modifier.size(16.dp))
            Text(if (showMultimodalLab) " Hide Multimodal" else " Multimodal Lab", style = MaterialTheme.typography.labelMedium)
          }
        }
      }
    }

    if (showMultimodalLab) {
      item {
        StudioCard(borderColor = MaterialTheme.colorScheme.secondary.copy(alpha = 0.5f)) {
          SectionHeader(
            title = "Multimodal Corpus & Live Stream Lab",
            subtitle = "Text embeddings, image/video file frames, and live Audio/CameraX streams",
            icon = Icons.Outlined.Sensors,
          )
          FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text("Feature Dim:", style = MaterialTheme.typography.labelMedium, modifier = Modifier.align(Alignment.CenterVertically))
            listOf(8, 16, 32).forEach { dim ->
              FilterChip(
                selected = multimodalDim == dim,
                onClick = { multimodalDim = dim },
                label = { Text("${dim}D", style = MaterialTheme.typography.labelSmall) },
              )
            }
          }

          // Primary: Text Data Corpus Vectorizer
          Text("1. Text Corpus Builder (Primary)", style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.primary)
          OutlinedTextField(
            value = textCorpusName,
            onValueChange = { textCorpusName = it },
            label = { Text("Text Dataset Name") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth().testTag("text_corpus_name_input"),
          )
          OutlinedTextField(
            value = textCorpusLines,
            onValueChange = { textCorpusLines = it },
            label = { Text("Labeled Text Lines (label|text per line)") },
            minLines = 3,
            maxLines = 6,
            textStyle = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp),
            modifier = Modifier.fillMaxWidth().testTag("text_corpus_lines_input"),
          )
          Button(
            onClick = { viewModel.createTextCorpusDataset(textCorpusName, textCorpusLines, multimodalDim) },
            modifier = Modifier.fillMaxWidth().testTag("build_text_dataset_btn"),
          ) {
            Icon(Icons.Outlined.TextFields, contentDescription = "Build text corpus dataset", modifier = Modifier.size(16.dp))
            Text(" Build Vectorized Text Dataset (${multimodalDim}D)")
          }

          // Media Files & Live Streams
          Text("2. Image, Video File & Live Sensor Streams", style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.primary)
          Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedTextField(
              value = mediaDatasetName,
              onValueChange = { mediaDatasetName = it },
              label = { Text("Target Dataset") },
              singleLine = true,
              modifier = Modifier.weight(1.2f),
            )
            OutlinedTextField(
              value = mediaSampleLabel,
              onValueChange = { mediaSampleLabel = it },
              label = { Text("Class Label") },
              singleLine = true,
              modifier = Modifier.weight(0.8f),
            )
          }
          FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            OutlinedButton(
              onClick = {
                imageSamplePicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
              },
              modifier = Modifier.testTag("extract_image_sample_btn"),
            ) {
              Icon(Icons.Outlined.Image, contentDescription = "Extract image file", modifier = Modifier.size(16.dp))
              Text(" Image File -> Row", style = MaterialTheme.typography.labelSmall)
            }
            OutlinedButton(
              onClick = {
                videoSamplePicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly))
              },
              modifier = Modifier.testTag("extract_video_sample_btn"),
            ) {
              Icon(Icons.Outlined.Videocam, contentDescription = "Extract video file", modifier = Modifier.size(16.dp))
              Text(" Video File -> Frames", style = MaterialTheme.typography.labelSmall)
            }
            FilterChip(
              selected = captureLiveToDataset,
              onClick = { captureLiveToDataset = !captureLiveToDataset },
              label = { Text(if (captureLiveToDataset) "Recording Live Stream" else "Enable Live Capture") },
              modifier = Modifier.testTag("toggle_live_capture_dataset_chip"),
            )
          }
          if (captureLiveToDataset) {
            LiveStreamCapturePanel(
              featureDim = multimodalDim,
              onFeatureFrame = { vec, modality ->
                viewModel.appendLiveStreamSample(mediaDatasetName, vec, mediaSampleLabel, modality)
              },
            )
          }
        }
      }
    }

    if (datasets.isEmpty()) {
      item {
        EmptyStudioState(
          icon = Icons.Outlined.TableChart,
          title = "No Datasets Yet",
          hint = "Create a custom CSV/JSONL/TXT dataset, import one from your device, generate a starter signal dataset, or build one via `execlab.datasets.create(...)` in Python.",
        )
      }
    }

    items(datasets, key = { it.id }) { d ->
      val isSelected = preview?.datasetId == d.id
      StudioCard(
        borderColor = if (isSelected) MaterialTheme.colorScheme.primary.copy(alpha = 0.7f) else MaterialTheme.colorScheme.outlineVariant,
      ) {
        Row(
          modifier = Modifier.fillMaxWidth(),
          horizontalArrangement = Arrangement.SpaceBetween,
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Column(modifier = Modifier.weight(1f)) {
            Text(d.name, style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text(
              "${d.format.uppercase()} • ${d.rowCount} rows × ${d.columnCount} cols • rev ${d.revision} • by ${d.lastModifiedBy}",
              style = MaterialTheme.typography.labelSmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
          StatusPill(label = d.format.uppercase(), color = MaterialTheme.colorScheme.primary)
        }
        Text(
          "Columns: ${d.schemaJson}",
          style = MaterialTheme.typography.labelSmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
          maxLines = 2,
          overflow = TextOverflow.Ellipsis,
        )
        FlowRow(
          horizontalArrangement = Arrangement.spacedBy(6.dp),
          verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
          Button(onClick = {
            pageOffset = 0
            searchQuery = ""
            viewModel.previewDataset(d.id, searchQuery = "", offset = 0, limit = 25)
          }) {
            Text(if (isSelected) "Refreshing" else "Inspect & Edit", style = MaterialTheme.typography.labelMedium)
          }
          if (d.format.lowercase() in setOf("csv", "jsonl", "txt")) {
            OutlinedButton(onClick = { viewModel.transformDataset(d.id, "shuffle") }) {
              Text("Shuffle", style = MaterialTheme.typography.labelSmall)
            }
            OutlinedButton(onClick = { viewModel.transformDataset(d.id, "sample", 10) }) {
              Text("Sample 10", style = MaterialTheme.typography.labelSmall)
            }
            OutlinedButton(onClick = { viewModel.splitDataset(d.id) }) {
              Text("80/10/10 Split", style = MaterialTheme.typography.labelSmall)
            }
          }
          OutlinedButton(onClick = {
            viewModel.exportDatasetToProject(d.id, "data/${d.name}.${d.format}")
          }) {
            Icon(Icons.Outlined.Download, contentDescription = "Export to workspace", modifier = Modifier.size(14.dp))
            Text(" Export", style = MaterialTheme.typography.labelSmall)
          }
          if (onOpenInPython != null) {
            OutlinedButton(onClick = {
              viewModel.runPythonCode(
                "import execlab\n" +
                  "ds = execlab.datasets.read('${d.id}', limit=10)\n" +
                  "print('Dataset:', '${d.name}', 'headers=', ds['headers'], 'rows=', ds['total_rows'])\n" +
                  "for r in ds['rows'][:5]: print(' ', r)"
              )
              onOpenInPython()
            }) {
              Icon(Icons.Outlined.Code, contentDescription = "Run Python transform", modifier = Modifier.size(14.dp))
              Text(" Python", style = MaterialTheme.typography.labelSmall)
            }
          }
          IconButton(
            onClick = { viewModel.deleteDataset(d.id) },
            modifier = Modifier.minimumInteractiveComponentSize(),
          ) {
            Icon(Icons.Outlined.Delete, contentDescription = "Delete dataset", tint = MaterialTheme.colorScheme.error)
          }
        }
      }
    }

    preview?.let { p ->
      item {
        StudioCard(borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.65f)) {
          SectionHeader(
            title = "Record Browser: ${p.datasetName}",
            subtitle = "${p.filteredRows} matching / ${p.totalRows} total rows (offset ${p.offset})",
            icon = Icons.Outlined.TableChart,
          )

          // Feature / Label column roles
          if (p.columns.isNotEmpty()) {
            Text("Column Schema & Feature / Label Roles", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary)
            FlowRow(
              horizontalArrangement = Arrangement.spacedBy(6.dp),
              verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
              p.columns.forEach { col ->
                val isLabel = col.role == "label"
                val isFeature = col.role == "feature"
                FilterChip(
                  selected = isFeature || isLabel,
                  onClick = {
                    val currentFeatures = p.columns.filter { it.role == "feature" }.map { it.name }.toMutableList()
                    val currentLabel = p.columns.firstOrNull { it.role == "label" }?.name
                    val nextLabel: String?
                    when {
                      isFeature -> {
                        currentFeatures.remove(col.name)
                        nextLabel = col.name
                      }
                      isLabel -> {
                        nextLabel = null
                      }
                      else -> {
                        currentFeatures.add(col.name)
                        nextLabel = currentLabel
                      }
                    }
                    viewModel.updateDatasetColumnConfig(p.datasetId, currentFeatures, nextLabel)
                  },
                  label = {
                    Text(
                      "${col.name}:${col.dtype} [${col.role.uppercase()}]",
                      style = MaterialTheme.typography.labelSmall,
                    )
                  },
                )
              }
            }
            Text(
              "Tap a column chip to cycle: FEATURE -> LABEL -> IGNORED",
              style = MaterialTheme.typography.labelSmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }

          // Search & filter bar
          Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
          ) {
            OutlinedTextField(
              value = searchQuery,
              onValueChange = { searchQuery = it },
              label = { Text("Filter rows...") },
              singleLine = true,
              modifier = Modifier.weight(1f),
            )
            OutlinedButton(onClick = {
              pageOffset = 0
              viewModel.previewDataset(p.datasetId, searchQuery = searchQuery, offset = 0, limit = 25)
            }) {
              Icon(Icons.Outlined.Search, contentDescription = "Filter", modifier = Modifier.size(16.dp))
              Text(" Filter", style = MaterialTheme.typography.labelSmall)
            }
          }

          // Inline editing toolbar (for CSV/JSON/JSONL/TXT when unfiltered)
          if (p.editable) {
            FlowRow(
              horizontalArrangement = Arrangement.spacedBy(6.dp),
              verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
              OutlinedButton(
                onClick = { showAddRowDialog = true },
                enabled = searchQuery.isBlank() && p.totalRows <= 25,
              ) {
                Icon(Icons.Outlined.Add, contentDescription = "Add row", modifier = Modifier.size(14.dp))
                Text(" Add Row", style = MaterialTheme.typography.labelSmall)
              }
              if (hasUnsavedRowEdits) {
                Button(onClick = {
                  viewModel.saveEditedDatasetRows(p.datasetId, p.headers, editableRows.toList())
                  hasUnsavedRowEdits = false
                }) {
                  Icon(Icons.Outlined.Save, contentDescription = "Save rows", modifier = Modifier.size(14.dp))
                  Text(" Save Revision", style = MaterialTheme.typography.labelSmall)
                }
              }
            }
          }

          // Tabular grid preview
          Column(
            modifier = Modifier
              .fillMaxWidth()
              .horizontalScroll(rememberScrollState())
              .background(MaterialTheme.colorScheme.surface, MaterialTheme.shapes.small)
              .border(1.dp, MaterialTheme.colorScheme.outlineVariant, MaterialTheme.shapes.small)
              .padding(8.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
          ) {
            Text(
              "# | " + p.headers.joinToString(" | "),
              style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp, color = MaterialTheme.colorScheme.primary),
            )
            if (editableRows.isEmpty()) {
              Text("(No matching rows)", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            } else {
              editableRows.forEachIndexed { rIdx, row ->
                Row(
                  horizontalArrangement = Arrangement.spacedBy(8.dp),
                  verticalAlignment = Alignment.CenterVertically,
                ) {
                  Text(
                    "${p.offset + rIdx} | ${row.joinToString(" | ")}",
                    style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurface),
                  )
                  if (p.editable && searchQuery.isBlank() && p.totalRows <= 25) {
                    TextButton(onClick = { editingRowIndex = rIdx }) {
                      Icon(Icons.Outlined.Edit, contentDescription = "Edit row", modifier = Modifier.size(14.dp))
                    }
                    TextButton(onClick = {
                      editableRows.removeAt(rIdx)
                      hasUnsavedRowEdits = true
                    }) {
                      Icon(Icons.Outlined.Delete, contentDescription = "Remove row", modifier = Modifier.size(14.dp), tint = MaterialTheme.colorScheme.error)
                    }
                  }
                }
              }
            }
          }

          // Pagination controls
          if (p.filteredRows > 25) {
            Row(
              modifier = Modifier.fillMaxWidth(),
              horizontalArrangement = Arrangement.SpaceBetween,
              verticalAlignment = Alignment.CenterVertically,
            ) {
              OutlinedButton(
                enabled = pageOffset > 0,
                onClick = {
                  pageOffset = (pageOffset - 25).coerceAtLeast(0)
                  viewModel.previewDataset(p.datasetId, searchQuery = searchQuery, offset = pageOffset, limit = 25)
                },
              ) { Text("Prev 25") }
              Text("Showing ${p.offset}–${(p.offset + p.rows.size)}", style = MaterialTheme.typography.labelSmall)
              OutlinedButton(
                enabled = pageOffset + 25 < p.filteredRows,
                onClick = {
                  pageOffset += 25
                  viewModel.previewDataset(p.datasetId, searchQuery = searchQuery, offset = pageOffset, limit = 25)
                },
              ) { Text("Next 25") }
            }
          }
        }
      }
    }
  }

  if (showCreateDialog) {
    CreateDatasetDialog(
      onDismiss = { showCreateDialog = false },
      onCreate = { name, format, headers, rows ->
        viewModel.createDataset(name, format, headers, rows)
        showCreateDialog = false
      },
    )
  }

  if (editingRowIndex >= 0 && preview != null && editingRowIndex < editableRows.size) {
    val activePreview = preview!!
    RowEditorDialog(
      title = "Edit Row #${activePreview.offset + editingRowIndex}",
      headers = activePreview.headers,
      initialValues = editableRows[editingRowIndex],
      onDismiss = { editingRowIndex = -1 },
      onConfirm = { newRow ->
        editableRows[editingRowIndex] = newRow
        hasUnsavedRowEdits = true
        editingRowIndex = -1
      },
    )
  }

  if (showAddRowDialog && preview != null) {
    val activePreview = preview!!
    RowEditorDialog(
      title = "Add Row to ${activePreview.datasetName}",
      headers = activePreview.headers,
      initialValues = List(activePreview.headers.size) { "" },
      onDismiss = { showAddRowDialog = false },
      onConfirm = { newRow ->
        editableRows.add(newRow)
        hasUnsavedRowEdits = true
        showAddRowDialog = false
      },
    )
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun CreateDatasetDialog(
  onDismiss: () -> Unit,
  onCreate: (String, String, List<String>, List<List<String>>) -> Unit,
) {
  var name by remember { mutableStateOf("custom_dataset") }
  var format by remember { mutableStateOf("csv") }
  var headersText by remember { mutableStateOf("feature_1, feature_2, label") }
  var rowsText by remember { mutableStateOf("0.1, 0.9, 1\n0.8, 0.2, 0\n0.5, 0.5, 1") }

  AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text("Create Dataset") },
    text = {
      Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedTextField(
          value = name,
          onValueChange = { name = it },
          label = { Text("Dataset Name") },
          singleLine = true,
          modifier = Modifier.fillMaxWidth(),
        )
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          listOf("csv", "jsonl", "json", "txt").forEach { fmt ->
            FilterChip(
              selected = format == fmt,
              onClick = {
                format = fmt
                if (fmt == "txt") {
                  headersText = "text"
                  rowsText = "Mobile edge inference prompt one\nQuantized Vulkan kernel benchmark sample"
                }
              },
              label = { Text(fmt.uppercase()) },
            )
          }
        }
        OutlinedTextField(
          value = headersText,
          onValueChange = { headersText = it },
          label = { Text("Columns (comma-separated)") },
          singleLine = true,
          modifier = Modifier.fillMaxWidth(),
        )
        OutlinedTextField(
          value = rowsText,
          onValueChange = { rowsText = it },
          label = { Text("Rows (one row per line, comma-separated)") },
          minLines = 3,
          maxLines = 6,
          textStyle = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp),
          modifier = Modifier.fillMaxWidth(),
        )
      }
    },
    confirmButton = {
      Button(
        onClick = {
          val headers = headersText.split(",").map { it.trim() }.filter { it.isNotEmpty() }.ifEmpty { listOf("value") }
          val rows = rowsText.lines().filter { it.isNotBlank() }.map { line ->
            if (format == "txt") listOf(line)
            else line.split(",").map { it.trim() }
          }
          onCreate(name, format, headers, rows)
        },
        enabled = name.isNotBlank(),
      ) { Text("Create") }
    },
    dismissButton = {
      TextButton(onClick = onDismiss) { Text("Cancel") }
    },
  )
}

@Composable
private fun RowEditorDialog(
  title: String,
  headers: List<String>,
  initialValues: List<String>,
  onDismiss: () -> Unit,
  onConfirm: (List<String>) -> Unit,
) {
  val cells = remember(initialValues) {
    mutableStateListOf<String>().apply {
      headers.forEachIndexed { idx, _ -> add(initialValues.getOrElse(idx) { "" }) }
    }
  }
  AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text(title) },
    text = {
      Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        headers.forEachIndexed { idx, colName ->
          OutlinedTextField(
            value = cells[idx],
            onValueChange = { cells[idx] = it },
            label = { Text(colName) },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
          )
        }
      }
    },
    confirmButton = {
      Button(onClick = { onConfirm(cells.toList()) }) { Text("Apply") }
    },
    dismissButton = {
      TextButton(onClick = onDismiss) { Text("Cancel") }
    },
  )
}
