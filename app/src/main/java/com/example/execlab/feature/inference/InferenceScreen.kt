package com.example.execlab.feature.inference

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.horizontalScroll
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.Analytics
import androidx.compose.material.icons.outlined.BatchPrediction
import androidx.compose.material.icons.outlined.Image
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Save
import androidx.compose.material.icons.outlined.Science
import androidx.compose.material.icons.outlined.Sensors
import androidx.compose.material.icons.outlined.Stream
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material.icons.outlined.UploadFile
import androidx.compose.material.icons.outlined.Videocam
import androidx.compose.material.icons.outlined.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.ModelFormat
import com.example.execlab.core.common.TensorDtype
import com.example.execlab.feature.workspace.EmptyStudioState
import com.example.execlab.feature.workspace.ExecuLabViewModel
import com.example.execlab.feature.workspace.SectionHeader
import com.example.execlab.feature.workspace.SimpleCreateDialog
import com.example.execlab.feature.workspace.StatusPill
import com.example.execlab.feature.workspace.StudioCard
import com.example.execlab.feature.workspace.TensorHeatmapCanvas
import com.example.execlab.feature.workspace.TensorHistogramCanvas
import com.example.execlab.model.registry.InputPreprocessor
import com.example.execlab.model.registry.InputRole
import com.example.execlab.model.registry.ModelSchemaCodec
import com.example.execlab.model.tensor.NpyCodec
import com.example.execlab.multimodal.LiveStreamCapturePanel
import com.example.execlab.runtime.RuntimeInputSpec
import com.example.ui.theme.MonoFontFamily
import org.json.JSONArray
import org.json.JSONObject

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun InferenceScreen(viewModel: ExecuLabViewModel) {
  val models by viewModel.models.collectAsStateWithLifecycle()
  val preferredModelId by viewModel.selectedInferenceModelId.collectAsStateWithLifecycle()
  val tensors by viewModel.tensors.collectAsStateWithLifecycle()
  val datasets by viewModel.datasets.collectAsStateWithLifecycle()
  val files by viewModel.activeFiles.collectAsStateWithLifecycle()
  val hw by viewModel.hardwareProfile.collectAsStateWithLifecycle()
  val lastResult by viewModel.lastInferenceResult.collectAsStateWithLifecycle()
  val isRunning by viewModel.isInferenceRunning.collectAsStateWithLifecycle()
  val slicePreview by viewModel.tensorSlicePreview.collectAsStateWithLifecycle()
  val diffResult by viewModel.tensorDiffResult.collectAsStateWithLifecycle()

  val runnableModels = models.filter {
    it.format == ModelFormat.BURN_WEIGHTS.wireName || it.format == ModelFormat.MODEL_BUNDLE.wireName
  }
  var selectedModelId by remember(runnableModels, preferredModelId) {
    mutableStateOf(
      preferredModelId?.takeIf { pid -> runnableModels.any { it.id == pid } }
        ?: runnableModels.firstOrNull()?.id ?: ""
    )
  }
  LaunchedEffect(preferredModelId) {
    if (!preferredModelId.isNullOrBlank() && runnableModels.any { it.id == preferredModelId }) {
      selectedModelId = preferredModelId!!
    }
  }
  val selectedModel = runnableModels.firstOrNull { it.id == selectedModelId } ?: runnableModels.firstOrNull()

  val availableMethods = remember(selectedModel?.methodsJson) {
    runCatching {
      val arr = JSONArray(selectedModel?.methodsJson ?: "[\"forward\"]")
      List(arr.length()) { arr.getString(it) }.ifEmpty { listOf("forward") }
    }.getOrDefault(listOf("forward"))
  }
  var selectedMethod by remember(availableMethods) { mutableStateOf(availableMethods.first()) }
  var selectedBackend by remember { mutableStateOf(BackendType.AUTO) }

  // Standard vs Advanced Mode (default = Standard Mode)
  var workbenchMode by remember { mutableStateOf("standard") } // standard | advanced
  var postprocessMode by remember { mutableStateOf("auto") } // auto | topk | stats
  var selectedBatchDatasetId by remember(datasets) { mutableStateOf(datasets.firstOrNull()?.id ?: "") }

  val modelMeta = remember(selectedModel?.exportMetadataJson) {
    ModelSchemaCodec.parseExportMeta(selectedModel?.exportMetadataJson ?: "{}")
  }
  val inputSchemas = remember(selectedModel?.inputSchemasJson) {
    ModelSchemaCodec.parseInputSchemas(selectedModel?.inputSchemasJson ?: "[]")
  }
  val outputSchemas = remember(selectedModel?.outputSchemasJson) {
    ModelSchemaCodec.parseOutputSchemas(selectedModel?.outputSchemasJson ?: "[]")
  }

  // Standard mode input states keyed by field index
  val textFieldValues = remember(selectedModel?.id) { mutableStateMapOf<Int, String>() }
  val shapeOverrides = remember(selectedModel?.id) { mutableStateMapOf<Int, String>() }
  val preparedBinarySpecs = remember(selectedModel?.id) { mutableStateMapOf<Int, Pair<RuntimeInputSpec, String>>() }
  var pendingImageIndex by remember { mutableStateOf<Int?>(null) }
  var pendingVideoIndex by remember { mutableStateOf<Int?>(null) }
  var pendingFileIndex by remember { mutableStateOf<Int?>(null) }
  var liveSensorInferenceEnabled by remember { mutableStateOf(false) }

  val photoPicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri: Uri? ->
    val idx = pendingImageIndex
    pendingImageIndex = null
    if (uri != null && idx != null) {
      val schema = inputSchemas.getOrNull(idx) ?: return@rememberLauncherForActivityResult
      viewModel.preprocessImageInput(uri, schema)?.let { pair ->
        preparedBinarySpecs[idx] = pair
      }
    }
  }
  val videoPicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri: Uri? ->
    val idx = pendingVideoIndex
    pendingVideoIndex = null
    if (uri != null && idx != null) {
      val schema = inputSchemas.getOrNull(idx) ?: return@rememberLauncherForActivityResult
      viewModel.extractVideoInputSpec(uri, schema)?.let { pair ->
        preparedBinarySpecs[idx] = pair
      }
    }
  }
  val inputFilePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
    val idx = pendingFileIndex
    pendingFileIndex = null
    if (uri != null && idx != null) {
      val schema = inputSchemas.getOrNull(idx) ?: return@rememberLauncherForActivityResult
      viewModel.preprocessFileUri(uri, schema)?.let { pair ->
        preparedBinarySpecs[idx] = pair
      }
      viewModel.importFileIntoWorkspace(uri, "data")
    }
  }

  // Advanced Tensor Lab fields
  val selectedInputTensorIds = remember { mutableStateListOf<String>() }
  var tensorName by remember { mutableStateOf("input_0") }
  var shapeInput by remember { mutableStateOf("1, 4") }
  var selectedDtype by remember { mutableStateOf(TensorDtype.FLOAT32) }
  var initMode by remember { mutableStateOf("normal") }
  var customValuesText by remember { mutableStateOf("") }
  var seedText by remember { mutableStateOf("42") }
  var showSaveExpDialog by remember { mutableStateOf(false) }

  fun assembleStandardSpecs(): List<RuntimeInputSpec> {
    return inputSchemas.mapIndexed { idx, schema ->
      when (schema.role) {
        InputRole.TEXT -> InputPreprocessor.buildTextSpec(
          schema,
          textFieldValues[idx] ?: "ExecuLab mobile AI prompt",
        )
        InputRole.SCALAR -> InputPreprocessor.buildScalarSpec(
          schema,
          textFieldValues[idx] ?: "1.0",
        )
        InputRole.IMAGE -> preparedBinarySpecs[idx]?.first ?: InputPreprocessor.buildArraySpec(
          schema,
          textFieldValues[idx] ?: "0.0",
          shapeOverrides[idx] ?: schema.shape.joinToString(","),
        )
        InputRole.FILE -> preparedBinarySpecs[idx]?.first ?: InputPreprocessor.buildArraySpec(
          schema,
          textFieldValues[idx] ?: "0.1, 0.2, 0.3, 0.4",
          shapeOverrides[idx] ?: schema.shape.joinToString(","),
        )
        InputRole.ARRAY, InputRole.TENSOR -> InputPreprocessor.buildArraySpec(
          schema,
          textFieldValues[idx] ?: "0.1, 0.2, 0.3, 0.4",
          shapeOverrides[idx] ?: schema.shape.joinToString(","),
        )
      }
    }
  }

  LazyColumn(
    modifier = Modifier
      .fillMaxSize()
      .testTag("inference_screen"),
    contentPadding = PaddingValues(12.dp),
    verticalArrangement = Arrangement.spacedBy(10.dp),
  ) {
    // 0. Mode Switcher (Standard Workbench vs Advanced Tensor Lab)
    item {
      StudioCard {
        SectionHeader(
          title = "Universal Inference Workbench",
          subtitle = if (workbenchMode == "standard") "Schema-driven inputs, preprocessing, batching & output analysis"
          else "Advanced raw tensor construction, transforms & diffing",
          icon = Icons.Outlined.Science,
        )
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          FilterChip(
            selected = workbenchMode == "standard",
            onClick = { workbenchMode = "standard" },
            label = { Text("Standard Workbench") },
            modifier = Modifier.testTag("inference_mode_standard"),
          )
          FilterChip(
            selected = workbenchMode == "advanced",
            onClick = { workbenchMode = "advanced" },
            label = { Text("Advanced: Tensor Lab") },
            modifier = Modifier.testTag("inference_mode_advanced"),
          )
        }
        if (isRunning) {
          LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
        }
      }
    }

    // 1. Model, Method & Schema Banner
    item {
      StudioCard {
        SectionHeader(
          title = "Model & Method",
          subtitle = selectedModel?.let { "${modelMeta.category.label} • ${it.format}" } ?: "Select a Burn weights or bundle model",
          icon = Icons.Outlined.Tune,
        )
        if (runnableModels.isEmpty()) {
          EmptyStudioState(
            icon = Icons.Outlined.Science,
            title = "No Validated Burn Models",
            hint = "Train & export a Burn model in Training Lab or import a .weights.json / .zip bundle in Models.",
          )
        } else {
          Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            runnableModels.forEach { m ->
              FilterChip(
                selected = m.id == selectedModel?.id,
                onClick = { selectedModelId = m.id },
                label = { Text(m.name) },
              )
            }
          }
          FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            availableMethods.forEach { method ->
              FilterChip(
                selected = selectedMethod == method,
                onClick = { selectedMethod = method },
                label = { Text("Method: $method", style = MaterialTheme.typography.labelSmall) },
              )
            }
          }
          if (modelMeta.schemaSource == "unavailable") {
            Row(
              verticalAlignment = Alignment.CenterVertically,
              horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
              Icon(Icons.Outlined.WarningAmber, contentDescription = "Schema unavailable", tint = MaterialTheme.colorScheme.tertiary, modifier = Modifier.size(16.dp))
              Text(
                "Schema metadata missing; using generic fallback form. Configure roles in Models if needed.",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.tertiary,
              )
            }
          }
        }
      }
    }

    // 2A. STANDARD MODE: Dynamic Schema-Driven Inputs
    if (workbenchMode == "standard") {
      item {
        StudioCard(modifier = Modifier.testTag("standard_inference_inputs")) {
          SectionHeader(
            title = "Model Inputs (${inputSchemas.size})",
            subtitle = "Automatically adapted to model input roles",
            icon = Icons.Outlined.UploadFile,
          )
          inputSchemas.forEachIndexed { idx, schema ->
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
              Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
              ) {
                Text("${schema.name} (${schema.role.label})", style = MaterialTheme.typography.titleSmall)
                StatusPill(label = "${schema.dtype.wireName} ${schema.shape}", color = MaterialTheme.colorScheme.primary)
              }

              when (schema.role) {
                InputRole.TEXT -> {
                  OutlinedTextField(
                    value = textFieldValues[idx] ?: "",
                    onValueChange = { textFieldValues[idx] = it },
                    label = { Text("Text / Prompt (${schema.preprocessing})") },
                    placeholder = { Text("Enter text sequence to tokenize...") },
                    modifier = Modifier.fillMaxWidth().testTag("std_text_input_$idx"),
                  )
                }
                InputRole.SCALAR -> {
                  OutlinedTextField(
                    value = textFieldValues[idx] ?: "1.0",
                    onValueChange = { textFieldValues[idx] = it },
                    label = { Text("Scalar value (${schema.dtype.wireName})") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth().testTag("std_scalar_input_$idx"),
                  )
                }
                InputRole.IMAGE -> {
                  FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Button(
                      onClick = {
                        pendingImageIndex = idx
                        photoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                      },
                      modifier = Modifier.testTag("std_image_picker_$idx"),
                    ) {
                      Icon(Icons.Outlined.Image, contentDescription = "Pick image", modifier = Modifier.size(16.dp))
                      Text(" Select Image", style = MaterialTheme.typography.labelMedium)
                    }
                    OutlinedButton(
                      onClick = {
                        pendingVideoIndex = idx
                        videoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly))
                      },
                      modifier = Modifier.testTag("std_video_picker_$idx"),
                    ) {
                      Icon(Icons.Outlined.Videocam, contentDescription = "Pick video", modifier = Modifier.size(16.dp))
                      Text(" Video File", style = MaterialTheme.typography.labelMedium)
                    }
                    Text(
                      preparedBinarySpecs[idx]?.second ?: "No media picked (zero-filled fallback if run)",
                      style = MaterialTheme.typography.labelSmall,
                      color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                  }
                }
                InputRole.FILE -> {
                  val workspaceDataFiles = files.filter { !it.isDirectory && (it.name.endsWith(".npy") || it.name.endsWith(".csv") || it.name.endsWith(".txt")) }
                  Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    workspaceDataFiles.take(6).forEach { f ->
                      FilterChip(
                        selected = preparedBinarySpecs[idx]?.second == f.relativePath,
                        onClick = {
                          viewModel.preprocessWorkspaceFileInput(f.relativePath, schema)?.let { spec ->
                            preparedBinarySpecs[idx] = spec to f.relativePath
                          }
                        },
                        label = { Text(f.name, style = MaterialTheme.typography.labelSmall) },
                      )
                    }
                    OutlinedButton(onClick = {
                      pendingFileIndex = idx
                      inputFilePicker.launch(arrayOf("*/*"))
                    }) {
                      Text("Device File", style = MaterialTheme.typography.labelSmall)
                    }
                  }
                }
                InputRole.ARRAY, InputRole.TENSOR -> {
                  Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedTextField(
                      value = textFieldValues[idx] ?: "0.1, 0.2, 0.3, 0.4",
                      onValueChange = { textFieldValues[idx] = it },
                      label = { Text("Values (comma-separated)") },
                      modifier = Modifier.weight(1.4f).testTag("std_array_input_$idx"),
                    )
                    OutlinedTextField(
                      value = shapeOverrides[idx] ?: schema.shape.joinToString(","),
                      onValueChange = { shapeOverrides[idx] = it },
                      label = { Text("Shape") },
                      singleLine = true,
                      modifier = Modifier.weight(0.6f),
                    )
                  }
                  FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    OutlinedButton(
                      onClick = {
                        pendingImageIndex = idx
                        photoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                      },
                    ) {
                      Icon(Icons.Outlined.Image, contentDescription = "Vectorize image", modifier = Modifier.size(14.dp))
                      Text(" Image", style = MaterialTheme.typography.labelSmall)
                    }
                    OutlinedButton(
                      onClick = {
                        pendingVideoIndex = idx
                        videoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly))
                      },
                    ) {
                      Icon(Icons.Outlined.Videocam, contentDescription = "Vectorize video", modifier = Modifier.size(14.dp))
                      Text(" Video", style = MaterialTheme.typography.labelSmall)
                    }
                  }
                }
              }
            }
          }

          if (selectedModel != null && inputSchemas.isNotEmpty()) {
            val targetSchema = inputSchemas.first()
            val streamDim = (targetSchema.shape.lastOrNull()?.toInt() ?: 16).coerceIn(4, 128)
            FilterChip(
              selected = liveSensorInferenceEnabled,
              onClick = { liveSensorInferenceEnabled = !liveSensorInferenceEnabled },
              leadingIcon = { Icon(Icons.Outlined.Sensors, contentDescription = "Live stream inference", modifier = Modifier.size(16.dp)) },
              label = { Text(if (liveSensorInferenceEnabled) "Hide Live Audio/Camera Inference" else "Live Audio / CameraX Inference") },
              modifier = Modifier.testTag("toggle_live_stream_inference_chip"),
            )
            if (liveSensorInferenceEnabled) {
              LiveStreamCapturePanel(
                featureDim = streamDim,
                onFeatureFrame = { vec, _ ->
                  val spec = RuntimeInputSpec(
                    name = targetSchema.name,
                    dtype = TensorDtype.FLOAT32,
                    shape = listOf(1L, vec.size.toLong()),
                    rawLittleEndianBytes = NpyCodec.floatsToBytes(vec),
                  )
                  viewModel.runDynamicInference(selectedModel.id, selectedMethod, selectedBackend, listOf(spec), warmupRun = true)
                },
              )
            }
          }
        }
      }

      // Batch Inference over Dataset
      if (selectedModel != null && datasets.isNotEmpty() && inputSchemas.isNotEmpty()) {
        item {
          StudioCard {
            SectionHeader(
              title = "Batch Dataset Inference",
              subtitle = "Run model across up to 32 rows from a registered dataset",
              icon = Icons.Outlined.BatchPrediction,
            )
            Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              datasets.forEach { d ->
                FilterChip(
                  selected = d.id == selectedBatchDatasetId,
                  onClick = { selectedBatchDatasetId = d.id },
                  label = { Text("${d.name} (${d.rowCount}r)", style = MaterialTheme.typography.labelSmall) },
                )
              }
            }
            OutlinedButton(
              onClick = {
                viewModel.runBatchInferenceFromDataset(
                  modelId = selectedModel.id,
                  methodName = selectedMethod,
                  backend = selectedBackend,
                  datasetId = selectedBatchDatasetId,
                  targetSchema = inputSchemas.first(),
                )
              },
              enabled = selectedBatchDatasetId.isNotBlank(),
              modifier = Modifier.fillMaxWidth(),
            ) {
              Text("Run Batch Inference Job")
            }
          }
        }
      }
    } else {
      // 2B. ADVANCED MODE: Tensor Laboratory
      item {
        StudioCard(modifier = Modifier.testTag("advanced_tensor_lab")) {
          SectionHeader(
            title = "Tensor Laboratory (Advanced)",
            subtitle = "Direct tensor synthesis (.npy binary backed), transforms & tensor diffing",
            icon = Icons.Outlined.Add,
          )
          Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedTextField(
              value = tensorName,
              onValueChange = { tensorName = it },
              label = { Text("Name") },
              singleLine = true,
              modifier = Modifier.weight(1f),
            )
            OutlinedTextField(
              value = shapeInput,
              onValueChange = { shapeInput = it },
              label = { Text("Shape (e.g. 1,4)") },
              singleLine = true,
              modifier = Modifier.weight(1f).testTag("tensor_shape_input"),
            )
          }
          FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            listOf(TensorDtype.FLOAT32, TensorDtype.INT64, TensorDtype.INT32, TensorDtype.UINT8, TensorDtype.BOOL).forEach { dt ->
              FilterChip(
                selected = selectedDtype == dt,
                onClick = { selectedDtype = dt },
                label = { Text(dt.wireName, style = MaterialTheme.typography.labelSmall) },
              )
            }
          }
          FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            listOf("zeros", "ones", "normal", "random", "range").forEach { mode ->
              FilterChip(
                selected = initMode == mode,
                onClick = { initMode = mode },
                label = { Text(mode, style = MaterialTheme.typography.labelSmall) },
              )
            }
          }
          Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedTextField(
              value = customValuesText,
              onValueChange = { customValuesText = it },
              label = { Text("Optional comma values") },
              singleLine = true,
              modifier = Modifier.weight(1.4f),
            )
            OutlinedTextField(
              value = seedText,
              onValueChange = { seedText = it },
              label = { Text("Seed") },
              singleLine = true,
              modifier = Modifier.weight(0.6f),
            )
          }
          Button(
            onClick = {
              val shape = shapeInput.split(',').mapNotNull { it.trim().toLongOrNull() }
              val customVals = customValuesText.trim().takeIf { it.isNotEmpty() }?.split(',')?.mapNotNull { it.trim().toDoubleOrNull() }?.toDoubleArray()
              viewModel.createTensor(
                name = tensorName,
                shape = shape,
                dtype = selectedDtype,
                mode = initMode,
                seed = seedText.toLongOrNull(),
                customValues = customVals,
              )
            },
            modifier = Modifier.fillMaxWidth().testTag("create_tensor_btn"),
          ) {
            Text("Create Tensor in Lab")
          }

          if (tensors.isNotEmpty()) {
            Text("Available Tensors (tap to attach as model input):", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
              tensors.take(12).forEach { t ->
                val attached = t.id in selectedInputTensorIds
                FilterChip(
                  selected = attached,
                  onClick = {
                    if (attached) selectedInputTensorIds.remove(t.id) else selectedInputTensorIds.add(t.id)
                    viewModel.loadTensorSlice(t.id)
                  },
                  label = { Text("${t.name} ${t.shapeJson} (${t.dtype})", style = MaterialTheme.typography.labelSmall) },
                )
              }
            }
            tensors.firstOrNull()?.let { latest ->
              Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                OutlinedButton(onClick = { viewModel.transformTensor(latest.id, "normalize") }) {
                  Text("Normalize Latest", style = MaterialTheme.typography.labelSmall)
                }
                OutlinedButton(onClick = { viewModel.exportTensorToWorkspace(latest.id, "data/${latest.name}.npy") }) {
                  Text("Export .npy", style = MaterialTheme.typography.labelSmall)
                }
                if (tensors.size >= 2) {
                  OutlinedButton(onClick = { viewModel.compareTensors(tensors[0].id, tensors[1].id) }) {
                    Text("Diff Top 2", style = MaterialTheme.typography.labelSmall)
                  }
                }
              }
            }
          }
        }
      }

      diffResult?.let { diff ->
        item {
          StudioCard(borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.5f)) {
            Text("Tensor Comparison", style = MaterialTheme.typography.titleSmall)
            Text(
              "Shape match: ${diff.shapeMatch} | MaxAbsDiff: ${"%.6f".format(diff.maxAbsDiff)} | RMSE: ${"%.6f".format(diff.rmse)}",
              style = TextStyle(fontFamily = MonoFontFamily, fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurface),
            )
          }
        }
      }
    }

    // 3. Backend Selection, Postprocessing & Execute Controls
    item {
      StudioCard {
        SectionHeader(title = "Execution & Acceleration Backend", icon = Icons.Outlined.PlayArrow)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          listOf(BackendType.AUTO, BackendType.XNNPACK, BackendType.VULKAN, BackendType.CPU_REFERENCE).forEach { b ->
            FilterChip(
              selected = selectedBackend == b,
              onClick = { selectedBackend = b },
              label = { Text(b.displayName, style = MaterialTheme.typography.labelSmall) },
            )
          }
        }
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          listOf("auto" to "Post: Auto", "topk" to "Top-K Softmax", "stats" to "Raw Tensor Stats").forEach { (k, lbl) ->
            FilterChip(
              selected = postprocessMode == k,
              onClick = { postprocessMode = k },
              label = { Text(lbl, style = MaterialTheme.typography.labelSmall) },
            )
          }
        }
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          Button(
            onClick = {
              selectedModel?.let { m ->
                if (workbenchMode == "standard") {
                  viewModel.runDynamicInference(m.id, selectedMethod, selectedBackend, assembleStandardSpecs())
                } else {
                  val inputs = selectedInputTensorIds.toList().ifEmpty { tensors.take(1).map { it.id } }
                  viewModel.runInference(m.id, selectedMethod, selectedBackend, inputs)
                }
              }
            },
            enabled = selectedModel != null && !isRunning,
            modifier = Modifier.weight(1f).testTag("run_inference_btn"),
          ) {
            Icon(Icons.Outlined.PlayArrow, contentDescription = "Run inference", modifier = Modifier.size(16.dp))
            Text(" Execute", style = MaterialTheme.typography.labelMedium)
          }
          OutlinedButton(
            onClick = {
              selectedModel?.let { m ->
                val inputs = selectedInputTensorIds.toList().ifEmpty { tensors.take(1).map { it.id } }
                viewModel.launchStreamingInference(m.id, selectedMethod, selectedBackend, inputs)
              }
            },
            enabled = selectedModel != null && !isRunning,
          ) {
            Icon(Icons.Outlined.Stream, contentDescription = "Stream", modifier = Modifier.size(16.dp))
            Text(" Stream", style = MaterialTheme.typography.labelMedium)
          }
        }
      }
    }

    // 4. Structured Output Inspector & 4-Way Backend Transparency
    item {
      if (lastResult == null) {
        if (workbenchMode == "advanced" && tensors.isNotEmpty() && slicePreview.isNotEmpty()) {
          val t = tensors.first()
          val hist = runCatching {
            val arr = JSONObject(t.previewJson).getJSONArray("histogram")
            List(arr.length()) { arr.getInt(it) }
          }.getOrDefault(emptyList())
          StudioCard {
            SectionHeader(title = "Latest Tensor Inspector: ${t.name}", subtitle = "${t.shapeJson} • ${t.dtype}", icon = Icons.Outlined.Analytics)
            Text(
              "min=${"%.4f".format(t.minVal)}  max=${"%.4f".format(t.maxVal)}  mean=${"%.4f".format(t.meanVal)}  std=${"%.4f".format(t.stdVal)}",
              style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp, color = MaterialTheme.colorScheme.primary),
            )
            TensorHistogramCanvas(bins = hist)
            TensorHeatmapCanvas(values = slicePreview)
          }
        } else {
          EmptyStudioState(
            icon = Icons.Outlined.Analytics,
            title = "Output Inspector Ready",
            hint = "Provide inputs above and execute a Burn weights or bundle model to inspect predictions, Top-K probabilities, shapes, and backend verification.",
          )
        }
      } else {
        val res = lastResult!!
        val deviceSupportsVulkan = hw?.vulkanSupported == true
        StudioCard(borderColor = MaterialTheme.colorScheme.secondary.copy(alpha = 0.6f)) {
          SectionHeader(
            title = "Output Inspector: ${res.modelName}.${res.methodName}",
            subtitle = "Latency: ${"%.2f".format(res.latencyMs)} ms | PSS: ${"%.1f".format(res.peakPssMb)} MB",
            icon = Icons.Outlined.Analytics,
            trailing = {
              OutlinedButton(onClick = { showSaveExpDialog = true }) {
                Icon(Icons.Outlined.Save, contentDescription = "Save experiment", modifier = Modifier.size(15.dp))
                Text(" Save", style = MaterialTheme.typography.labelSmall)
              }
            },
          )
          // 4-Tier Backend Status
          Text(
            "Device Available: XNNPACK${if (deviceSupportsVulkan) ", Vulkan" else ""} | " +
              "Selected: ${res.requestedBackend.displayName} | " +
              "Actual Executed: ${res.actualBackend}",
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
          Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
            StatusPill(
              label = "Actual: ${res.actualBackend}",
              color = if (res.cpuFallback) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.secondary,
            )
            if (res.cpuFallback) {
              StatusPill(label = "CPU Fallback", color = MaterialTheme.colorScheme.tertiary)
            }
          }
          res.outputs.forEach { out ->
            val outSchema = outputSchemas.getOrNull(out.index)
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
              if (out.tensorEntity != null) {
                val t = out.tensorEntity
                val preview = runCatching {
                  val obj = JSONObject(t.previewJson)
                  val vArr = obj.getJSONArray("values")
                  val hArr = obj.getJSONArray("histogram")
                  List(vArr.length()) { vArr.getDouble(it) } to List(hArr.length()) { hArr.getInt(it) }
                }.getOrDefault(emptyList<Double>() to emptyList())
                Text(
                  "${outSchema?.name ?: "Output[${out.index}]"} ${t.shapeJson} (${t.dtype}) • ${t.elementCount} elems",
                  style = MaterialTheme.typography.titleSmall,
                )
                val showTopK = postprocessMode == "topk" ||
                  (postprocessMode == "auto" && (outSchema?.role == "probabilities" || outSchema?.role == "logits"))
                if (showTopK && preview.first.isNotEmpty()) {
                  val topK = InputPreprocessor.postprocessTopK(preview.first, outSchema?.labels.orEmpty(), 5)
                  Text("Top-K Softmax Predictions:", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.secondary)
                  topK.forEach { (lbl, prob) ->
                    Text(
                      "  $lbl : ${"%.2f".format(prob * 100.0)}%",
                      style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurface),
                    )
                  }
                }
                Text(
                  "min=${"%.4f".format(t.minVal)} max=${"%.4f".format(t.maxVal)} mean=${"%.4f".format(t.meanVal)} std=${"%.4f".format(t.stdVal)}" +
                    (out.diffFromPreviousMaxAbs?.let { " | Δprev=${"%.5f".format(it)}" } ?: ""),
                  style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp, color = MaterialTheme.colorScheme.primary),
                )
                TensorHistogramCanvas(bins = preview.second)
                TensorHeatmapCanvas(values = preview.first)
              } else {
                Text("Output[${out.index}] (${out.kind}): ${out.scalarValue}", style = MaterialTheme.typography.bodySmall)
              }
            }
          }
        }
      }
    }

    item { Spacer(Modifier.height(16.dp)) }
  }

  if (showSaveExpDialog) {
    SimpleCreateDialog(
      title = "Save Inference Experiment",
      label = "Experiment Name",
      initial = "${lastResult?.modelName ?: "model"}_${selectedMethod}",
      onDismiss = { showSaveExpDialog = false },
      onConfirm = { name ->
        viewModel.saveLastInferenceAsExperiment(name)
        showSaveExpDialog = false
      },
    )
  }
}
