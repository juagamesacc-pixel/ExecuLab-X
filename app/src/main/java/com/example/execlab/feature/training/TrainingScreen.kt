package com.example.execlab.feature.training

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.Dataset
import androidx.compose.material.icons.outlined.Download
import androidx.compose.material.icons.outlined.ModelTraining
import androidx.compose.material.icons.outlined.Pause
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Save
import androidx.compose.material.icons.outlined.Science
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material.icons.outlined.Upload
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.execlab.core.common.JobStatus
import com.example.execlab.feature.workspace.EmptyStudioState
import com.example.execlab.feature.workspace.ExecuLabViewModel
import com.example.execlab.feature.workspace.PythonSyntaxTransformation
import com.example.execlab.feature.workspace.SectionHeader
import com.example.execlab.feature.workspace.StatusPill
import com.example.execlab.feature.workspace.StudioCard
import com.example.execlab.training.ExportInputSpec
import com.example.execlab.training.NativeTrainingEngine
import com.example.execlab.training.SplitConfig
import com.example.execlab.training.TrainingHyperparams
import com.example.execlab.training.TrainingJsonCodec
import com.example.execlab.training.TrainingLayerSpec
import com.example.ui.theme.MonoFontFamily
import org.json.JSONArray

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun TrainingScreen(
  viewModel: ExecuLabViewModel,
  onOpenInInference: () -> Unit,
  onOpenDatasets: () -> Unit,
) {
  val trainingModels by viewModel.trainingModels.collectAsStateWithLifecycle()
  val trainingJobs by viewModel.trainingJobs.collectAsStateWithLifecycle()
  val checkpoints by viewModel.trainingCheckpoints.collectAsStateWithLifecycle()
  val datasets by viewModel.datasets.collectAsStateWithLifecycle()
  val datasetPreview by viewModel.datasetPreview.collectAsStateWithLifecycle()
  val runtimeStatus by viewModel.runtimeStatus.collectAsStateWithLifecycle()
  val lastEval by viewModel.lastTrainingEval.collectAsStateWithLifecycle()
  val lastExport by viewModel.lastExportResult.collectAsStateWithLifecycle()
  val isExporting by viewModel.isExportingModel.collectAsStateWithLifecycle()

  var activeTab by remember { mutableStateOf("create") } // create | configure | monitor | export

  // ---- Model Creation State ----
  var modelNameInput by remember { mutableStateOf("iris_burn_v1") }
  var frameworkChoice by remember { mutableStateOf("burn_native") } // burn_native | native_kotlin_mlp | python_numpy_nn | python_custom_script
  var archChoice by remember { mutableStateOf("mlp_classifier") } // mlp_classifier | conv1d_sequence | residual_mlp | text_classifier | mlp_regressor | linear_logistic | custom_python
  var layerTypeChoice by remember { mutableStateOf("linear") } // linear | conv1d | layernorm | residual
  var useLayerNorm by remember { mutableStateOf(false) }
  var inputDimStr by remember { mutableStateOf("4") }
  var outputDimStr by remember { mutableStateOf("3") }
  var hiddenLayersStr by remember { mutableStateOf("16, 8") }
  var activationChoice by remember { mutableStateOf("relu") }
  var lossChoice by remember { mutableStateOf("cross_entropy") }
  var optimizerChoice by remember { mutableStateOf("adam") }
  var customPyCode by remember {
    mutableStateOf(TrainingJsonCodec.defaultPythonTrainingScript("iris_burn_v1", 4, 3))
  }

  // ---- Selection State ----
  var selectedModelId by remember { mutableStateOf<String?>(null) }
  var selectedDatasetId by remember { mutableStateOf<String?>(null) }
  var selectedJobId by remember { mutableStateOf<String?>(null) }
  var selectedCheckpointId by remember { mutableStateOf<String?>(null) }

  // ---- Training Config State ----
  val selectedFeatures = remember { mutableStateListOf<String>() }
  var selectedLabel by remember { mutableStateOf("") }
  var enginePath by remember { mutableStateOf("burn_native") } // burn_native | native_kotlin | python_numpy
  var trainRatioStr by remember { mutableStateOf("0.7") }
  var valRatioStr by remember { mutableStateOf("0.15") }
  var testRatioStr by remember { mutableStateOf("0.15") }
  var batchSizeStr by remember { mutableStateOf("8") }
  var epochsStr by remember { mutableStateOf("25") }
  var lrStr by remember { mutableStateOf("0.03") }
  var seedStr by remember { mutableStateOf("42") }
  var shuffleEnabled by remember { mutableStateOf(true) }
  var valFreqStr by remember { mutableStateOf("1") }
  var ckptFreqStr by remember { mutableStateOf("5") }
  var patienceStr by remember { mutableStateOf("0") }

  // ---- Export State ----
  var exportInputName by remember { mutableStateOf("features") }
  var exportShapeStr by remember { mutableStateOf("1, 4") }
  var exportDtype by remember { mutableStateOf("float32") }
  var exportBackend by remember { mutableStateOf("auto") }
  var exportFormat by remember { mutableStateOf("weights_json") } // weights_json | bundle

  LaunchedEffect(trainingModels) {
    if (selectedModelId == null && trainingModels.isNotEmpty()) {
      selectedModelId = trainingModels.first().id
    }
  }
  LaunchedEffect(datasets) {
    if (selectedDatasetId == null && datasets.isNotEmpty()) {
      selectedDatasetId = datasets.first().id
    }
  }
  LaunchedEffect(selectedDatasetId) {
    selectedDatasetId?.let { viewModel.previewDataset(it) }
  }
  LaunchedEffect(datasetPreview?.datasetId) {
    val hdrs = datasetPreview?.headers.orEmpty()
    if (hdrs.size >= 2) {
      selectedFeatures.clear()
      selectedFeatures.addAll(hdrs.dropLast(1))
      selectedLabel = hdrs.last()
      inputDimStr = selectedFeatures.size.toString()
      exportShapeStr = "1, ${selectedFeatures.size}"
    }
  }
  LaunchedEffect(trainingJobs) {
    if (selectedJobId == null && trainingJobs.isNotEmpty()) {
      selectedJobId = trainingJobs.first().id
    }
  }

  val activeModel = trainingModels.firstOrNull { it.id == selectedModelId } ?: trainingModels.firstOrNull()
  val activeJob = trainingJobs.firstOrNull { it.id == selectedJobId }
    ?: trainingJobs.firstOrNull { it.trainingModelId == activeModel?.id }
    ?: trainingJobs.firstOrNull()
  val modelCheckpoints = remember(checkpoints, activeModel?.id) {
    if (activeModel == null) checkpoints else checkpoints.filter { it.trainingModelId == activeModel.id }
  }

  LazyColumn(
    modifier = Modifier
      .fillMaxSize()
      .testTag("training_screen"),
    contentPadding = PaddingValues(12.dp),
    verticalArrangement = Arrangement.spacedBy(10.dp),
  ) {
    // Header & Sub-Tabs
    item {
      StudioCard {
        SectionHeader(
          title = "Model Training Laboratory",
          subtitle = "Variable architectures • Train on device (Burn Vulkan/Flex, Kotlin, NumPy) • Export Weights",
          icon = Icons.Outlined.ModelTraining,
        )
        Row(
          modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState()),
          horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
          FilterChip(
            selected = activeTab == "create",
            onClick = { activeTab = "create" },
            label = { Text("1. Create Model (${trainingModels.size})") },
            modifier = Modifier.testTag("training_tab_create"),
          )
          FilterChip(
            selected = activeTab == "configure",
            onClick = { activeTab = "configure" },
            label = { Text("2. Configure & Train") },
            modifier = Modifier.testTag("training_tab_configure"),
          )
          FilterChip(
            selected = activeTab == "monitor",
            onClick = { activeTab = "monitor" },
            label = { Text("3. Monitor (${trainingJobs.size})") },
            modifier = Modifier.testTag("training_tab_monitor"),
          )
          FilterChip(
            selected = activeTab == "export",
            onClick = { activeTab = "export" },
            label = { Text("4. Export & Deploy") },
            modifier = Modifier.testTag("training_tab_export"),
          )
        }
      }
    }

    when (activeTab) {
      // ============================================================
      // TAB 1: CREATE MODEL ARCHITECTURE
      // ============================================================
      "create" -> {
        item {
          StudioCard {
            SectionHeader(
              title = "New Trainable Model Project",
              subtitle = "Build variable neural layer architectures & export portable model weights",
              icon = Icons.Outlined.Add,
            )
            OutlinedTextField(
              value = modelNameInput,
              onValueChange = { modelNameInput = it },
              label = { Text("Model Project Name") },
              singleLine = true,
              modifier = Modifier.fillMaxWidth().testTag("train_model_name_input"),
            )
            Text("Training Framework Pathway", style = MaterialTheme.typography.labelMedium)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              listOf(
                "burn_native" to "Rust Burn (Vulkan GPU / Flex)",
                "native_kotlin_mlp" to "Native Kotlin / XNNPACK",
                "python_numpy_nn" to "Python NumPy NN (Chaquopy)",
                "python_custom_script" to "Custom Python Script",
              ).forEach { (id, lbl) ->
                FilterChip(
                  selected = frameworkChoice == id,
                  onClick = {
                    frameworkChoice = id
                    enginePath = when {
                      id.startsWith("python") -> "python_numpy"
                      id == "burn_native" -> "burn_native"
                      else -> "native_kotlin"
                    }
                  },
                  label = { Text(lbl, style = MaterialTheme.typography.labelSmall) },
                )
              }
            }
            Text("Architecture Preset & Neural Layers", style = MaterialTheme.typography.labelMedium)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              listOf(
                "mlp_classifier" to "MLP Classifier",
                "conv1d_sequence" to "Conv1D Sequence",
                "residual_mlp" to "Residual + Norm MLP",
                "text_classifier" to "Text Classifier",
                "mlp_regressor" to "MLP Regressor",
                "linear_logistic" to "Linear / Logistic",
                "custom_python" to "Custom Python",
              ).forEach { (id, lbl) ->
                FilterChip(
                  selected = archChoice == id,
                  onClick = {
                    archChoice = id
                    lossChoice = if (id == "mlp_regressor") "mse" else "cross_entropy"
                    if (id == "mlp_regressor") outputDimStr = "1"
                    when (id) {
                      "conv1d_sequence" -> layerTypeChoice = "conv1d"
                      "residual_mlp" -> {
                        layerTypeChoice = "residual"
                        useLayerNorm = true
                        hiddenLayersStr = "16, 16"
                      }
                      "text_classifier" -> {
                        layerTypeChoice = "linear"
                        useLayerNorm = true
                        activationChoice = "gelu"
                      }
                      else -> layerTypeChoice = "linear"
                    }
                  },
                  label = { Text(lbl, style = MaterialTheme.typography.labelSmall) },
                )
              }
            }
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              listOf("linear" to "Dense Linear", "conv1d" to "Conv1D", "layernorm" to "LayerNorm", "residual" to "Residual Block").forEach { (lt, lbl) ->
                FilterChip(
                  selected = layerTypeChoice == lt,
                  onClick = { layerTypeChoice = lt },
                  label = { Text(lbl, style = MaterialTheme.typography.labelSmall) },
                )
              }
              FilterChip(
                selected = useLayerNorm,
                onClick = { useLayerNorm = !useLayerNorm },
                label = { Text("LayerNorm", style = MaterialTheme.typography.labelSmall) },
              )
            }

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
              OutlinedTextField(
                value = inputDimStr,
                onValueChange = { inputDimStr = it },
                label = { Text("Input Dim") },
                singleLine = true,
                modifier = Modifier.weight(1f),
              )
              OutlinedTextField(
                value = outputDimStr,
                onValueChange = { outputDimStr = it },
                label = { Text("Output Dim") },
                singleLine = true,
                modifier = Modifier.weight(1f),
              )
              OutlinedTextField(
                value = hiddenLayersStr,
                onValueChange = { hiddenLayersStr = it },
                label = { Text("Hidden Layers") },
                singleLine = true,
                modifier = Modifier.weight(1.3f),
              )
            }

            Text("Hidden Activation, Loss & Optimizer", style = MaterialTheme.typography.labelMedium)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              listOf("relu", "gelu", "tanh", "sigmoid", "linear").forEach { act ->
                FilterChip(
                  selected = activationChoice == act,
                  onClick = { activationChoice = act },
                  label = { Text(act.uppercase(), style = MaterialTheme.typography.labelSmall) },
                )
              }
              listOf("cross_entropy", "mse", "bce").forEach { loss ->
                FilterChip(
                  selected = lossChoice == loss,
                  onClick = { lossChoice = loss },
                  label = { Text("Loss: $loss", style = MaterialTheme.typography.labelSmall) },
                )
              }
              listOf("adam", "sgd").forEach { opt ->
                FilterChip(
                  selected = optimizerChoice == opt,
                  onClick = { optimizerChoice = opt },
                  label = { Text("Opt: ${opt.uppercase()}", style = MaterialTheme.typography.labelSmall) },
                )
              }
            }

            val inD = inputDimStr.toIntOrNull()?.coerceIn(1, 4096) ?: 4
            val outD = outputDimStr.toIntOrNull()?.coerceIn(1, 4096) ?: 3
            val hiddenList = hiddenLayersStr.split(',').mapNotNull { it.trim().toIntOrNull() }.filter { it > 0 }
            val previewLayers = TrainingJsonCodec.buildDefaultLayers(
              architectureType = archChoice,
              inputDim = inD,
              outputDim = outD,
              hiddenUnits = hiddenList,
              hiddenActivation = activationChoice,
              layerType = layerTypeChoice,
              useNorm = useLayerNorm,
            )
            val paramCount = TrainingJsonCodec.countParameters(previewLayers)
            val estRamKb = (paramCount * 8L * 4L) / 1024L + 64L

            Text(
              "Layers: ${previewLayers.joinToString(" → ") { "${it.layerType}:${it.inFeatures}x${it.outFeatures}(${it.activation})" }} • Params: $paramCount (~${estRamKb} KB RAM)",
              style = MaterialTheme.typography.labelSmall,
              color = if (paramCount > NativeTrainingEngine.MAX_RECOMMENDED_PARAMS_MOBILE) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.secondary,
            )

            if (frameworkChoice.startsWith("python")) {
              Text("Custom Python Model / Training Definition (Chaquopy)", style = MaterialTheme.typography.labelMedium)
              val syntax = PythonSyntaxTransformation(
                keywordColor = MaterialTheme.colorScheme.primary,
                stringColor = MaterialTheme.colorScheme.secondary,
                commentColor = MaterialTheme.colorScheme.onSurfaceVariant,
                numberColor = MaterialTheme.colorScheme.tertiary,
                builtinColor = MaterialTheme.colorScheme.primaryContainer,
              )
              BasicTextField(
                value = customPyCode,
                onValueChange = { customPyCode = it },
                textStyle = TextStyle(
                  fontFamily = MonoFontFamily,
                  fontSize = 11.sp,
                  color = MaterialTheme.colorScheme.onSurface,
                ),
                cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
                visualTransformation = syntax,
                modifier = Modifier
                  .fillMaxWidth()
                  .height(140.dp)
                  .background(MaterialTheme.colorScheme.surfaceContainerLowest)
                  .border(1.dp, MaterialTheme.colorScheme.outline)
                  .padding(8.dp),
              )
            }

            Button(
              onClick = {
                viewModel.createTrainingModel(
                  name = modelNameInput,
                  framework = frameworkChoice,
                  architectureType = archChoice,
                  inputDim = inD,
                  outputDim = outD,
                  layers = previewLayers,
                  lossFunction = lossChoice,
                  optimizerType = optimizerChoice,
                  pythonCode = customPyCode,
                )
              },
              modifier = Modifier.fillMaxWidth().testTag("create_training_model_btn"),
            ) {
              Icon(Icons.Outlined.Add, contentDescription = "Create training model", modifier = Modifier.size(18.dp))
              Text(" Create & Save Model Architecture")
            }
          }
        }

        item {
          SectionHeader(
            title = "Training Model Projects (${trainingModels.size})",
            subtitle = "Select a model project to configure, train, or export",
          )
        }
        if (trainingModels.isEmpty()) {
          item {
            EmptyStudioState(
              icon = Icons.Outlined.ModelTraining,
              title = "No Training Models Yet",
              hint = "Create a model architecture above or use MCP tool training.create_model.",
            )
          }
        } else {
          items(trainingModels.size, key = { trainingModels[it].id }) { idx ->
            val m = trainingModels[idx]
            val selected = m.id == activeModel?.id
            StudioCard(
              modifier = Modifier.clickable {
                selectedModelId = m.id
                exportShapeStr = "1, ${m.inputDim}"
              },
              borderColor = if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outline,
            ) {
              Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
              ) {
                Column(modifier = Modifier.weight(1f)) {
                  Text(m.name, style = MaterialTheme.typography.titleSmall)
                  Text(
                    "${m.architectureType} • ${m.framework} • ${m.inputDim}→${m.outputDim} (${m.parameterCount} params)",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                  )
                }
                StatusPill(
                  label = m.status,
                  color = when (m.status) {
                    "EXPORTED" -> MaterialTheme.colorScheme.secondary
                    "TRAINED" -> MaterialTheme.colorScheme.primary
                    else -> MaterialTheme.colorScheme.tertiary
                  },
                )
              }
              Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                OutlinedButton(onClick = {
                  selectedModelId = m.id
                  activeTab = "configure"
                }) {
                  Text("Configure & Train", style = MaterialTheme.typography.labelSmall)
                }
                OutlinedButton(onClick = {
                  selectedModelId = m.id
                  activeTab = "export"
                }) {
                  Text("Export Pipeline", style = MaterialTheme.typography.labelSmall)
                }
              }
            }
          }
        }
      }

      // ============================================================
      // TAB 2: CONFIGURE DATASET, SPLITS, HYPERPARAMETERS & LAUNCH
      // ============================================================
      "configure" -> {
        item {
          StudioCard {
            SectionHeader(
              title = "1. Model & Execution Engine",
              subtitle = "Rust Burn (Vulkan WGPU / Flex) vs Native Kotlin vs Python NumPy",
              icon = Icons.Outlined.Tune,
            )
            if (trainingModels.isEmpty()) {
              Text("Create a training model first in Tab 1.", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
            } else {
              Row(
                modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
              ) {
                trainingModels.forEach { m ->
                  FilterChip(
                    selected = activeModel?.id == m.id,
                    onClick = { selectedModelId = m.id },
                    label = { Text("${m.name} (${m.inputDim}→${m.outputDim})") },
                  )
                }
              }
            }
            Text("Execution Pathway", style = MaterialTheme.typography.labelMedium)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              FilterChip(
                selected = enginePath == "burn_native",
                onClick = { enginePath = "burn_native" },
                label = { Text("Burn (${if (runtimeStatus.vulkanEnabled) "Vulkan if ON" else "XNNPACK/Flex"})") },
                modifier = Modifier.testTag("engine_path_burn"),
              )
              FilterChip(
                selected = enginePath == "native_kotlin",
                onClick = { enginePath = "native_kotlin" },
                label = { Text("Native Kotlin Engine") },
                modifier = Modifier.testTag("engine_path_native"),
              )
              FilterChip(
                selected = enginePath == "python_numpy",
                onClick = { enginePath = "python_numpy" },
                label = { Text("Python NumPy (${if (runtimeStatus.numpyAvailable) "Ready" else "Check"})") },
                modifier = Modifier.testTag("engine_path_python"),
              )
            }
            Text(
              "Global Acceleration State: ${if (runtimeStatus.vulkanEnabled) "Vulkan ON (Burn WGPU when supported)" else "Vulkan OFF -> XNNPACK CPU"}. Toggle anytime from the top-right sliding panel.",
              style = MaterialTheme.typography.labelSmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
        }

        item {
          StudioCard {
            SectionHeader(
              title = "2. Dataset, Features, Label & Split",
              icon = Icons.Outlined.Dataset,
              trailing = {
                OutlinedButton(
                  onClick = { viewModel.createStarterTabularDataset() },
                  modifier = Modifier.testTag("create_starter_dataset_btn"),
                ) {
                  Text("Starter Iris CSV", style = MaterialTheme.typography.labelSmall)
                }
              },
            )
            if (datasets.isEmpty()) {
              Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("No datasets found. Tap 'Starter Iris CSV' or open Datasets.", style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f))
                OutlinedButton(onClick = onOpenDatasets) { Text("Datasets") }
              }
            } else {
              Row(
                modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
              ) {
                datasets.forEach { ds ->
                  FilterChip(
                    selected = selectedDatasetId == ds.id,
                    onClick = { selectedDatasetId = ds.id },
                    label = { Text("${ds.name} (${ds.rowCount}r)") },
                  )
                }
              }
              val headers = datasetPreview?.headers.orEmpty()
              if (headers.isNotEmpty()) {
                Text("Feature Columns (${selectedFeatures.size} selected):", style = MaterialTheme.typography.labelMedium)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                  headers.forEach { h ->
                    val isFeat = h in selectedFeatures
                    FilterChip(
                      selected = isFeat,
                      onClick = {
                        if (isFeat && selectedFeatures.size > 1) selectedFeatures.remove(h)
                        else if (!isFeat && h != selectedLabel) selectedFeatures.add(h)
                      },
                      label = { Text(h, style = MaterialTheme.typography.labelSmall) },
                    )
                  }
                }
                Text("Label (Target) Column:", style = MaterialTheme.typography.labelMedium)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                  headers.forEach { h ->
                    FilterChip(
                      selected = selectedLabel == h,
                      onClick = {
                        selectedLabel = h
                        selectedFeatures.remove(h)
                      },
                      label = { Text(h, style = MaterialTheme.typography.labelSmall) },
                    )
                  }
                }
              }
              Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                OutlinedTextField(value = trainRatioStr, onValueChange = { trainRatioStr = it }, label = { Text("Train") }, singleLine = true, modifier = Modifier.weight(1f))
                OutlinedTextField(value = valRatioStr, onValueChange = { valRatioStr = it }, label = { Text("Val") }, singleLine = true, modifier = Modifier.weight(1f))
                OutlinedTextField(value = testRatioStr, onValueChange = { testRatioStr = it }, label = { Text("Test") }, singleLine = true, modifier = Modifier.weight(1f))
              }
            }
          }
        }

        item {
          StudioCard {
            SectionHeader(title = "3. Hyperparameters & Schedule", icon = Icons.Outlined.Science)
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              OutlinedTextField(value = epochsStr, onValueChange = { epochsStr = it }, label = { Text("Epochs") }, singleLine = true, modifier = Modifier.weight(1f))
              OutlinedTextField(value = batchSizeStr, onValueChange = { batchSizeStr = it }, label = { Text("Batch Size") }, singleLine = true, modifier = Modifier.weight(1f))
              OutlinedTextField(value = lrStr, onValueChange = { lrStr = it }, label = { Text("LR") }, singleLine = true, modifier = Modifier.weight(1f))
            }
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              OutlinedTextField(value = seedStr, onValueChange = { seedStr = it }, label = { Text("Seed") }, singleLine = true, modifier = Modifier.weight(1f))
              OutlinedTextField(value = valFreqStr, onValueChange = { valFreqStr = it }, label = { Text("Val Freq") }, singleLine = true, modifier = Modifier.weight(1f))
              OutlinedTextField(value = ckptFreqStr, onValueChange = { ckptFreqStr = it }, label = { Text("Ckpt Freq") }, singleLine = true, modifier = Modifier.weight(1f))
              OutlinedTextField(value = patienceStr, onValueChange = { patienceStr = it }, label = { Text("EarlyStop") }, singleLine = true, modifier = Modifier.weight(1f))
            }
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
              Text("Shuffle Mini-Batches Every Epoch", style = MaterialTheme.typography.bodySmall)
              Switch(checked = shuffleEnabled, onCheckedChange = { shuffleEnabled = it })
            }

            if (modelCheckpoints.isNotEmpty()) {
              Text("Optional Resume Checkpoint:", style = MaterialTheme.typography.labelMedium)
              Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                FilterChip(
                  selected = selectedCheckpointId == null,
                  onClick = { selectedCheckpointId = null },
                  label = { Text("Fresh Init") },
                )
                modelCheckpoints.take(5).forEach { ck ->
                  FilterChip(
                    selected = selectedCheckpointId == ck.id,
                    onClick = { selectedCheckpointId = ck.id },
                    label = { Text("ep=${ck.epoch} (${"%.3f".format(ck.valLoss)})") },
                  )
                }
              }
            }

            Button(
              onClick = {
                val m = activeModel ?: return@Button
                val did = selectedDatasetId ?: return@Button
                viewModel.startTrainingJob(
                  trainingModelId = m.id,
                  datasetId = did,
                  featureColumns = selectedFeatures.toList(),
                  labelColumn = selectedLabel,
                  splitConfig = SplitConfig(
                    trainRatio = trainRatioStr.toDoubleOrNull() ?: 0.7,
                    valRatio = valRatioStr.toDoubleOrNull() ?: 0.15,
                    testRatio = testRatioStr.toDoubleOrNull() ?: 0.15,
                  ),
                  hyperparams = TrainingHyperparams(
                    batchSize = batchSizeStr.toIntOrNull() ?: 8,
                    epochs = epochsStr.toIntOrNull() ?: 25,
                    learningRate = lrStr.toDoubleOrNull() ?: 0.03,
                    optimizer = optimizerChoice,
                    lossFunction = lossChoice,
                    seed = seedStr.toLongOrNull() ?: 42L,
                    shuffle = shuffleEnabled,
                    validationFrequency = valFreqStr.toIntOrNull() ?: 1,
                    checkpointFrequency = ckptFreqStr.toIntOrNull() ?: 5,
                    earlyStoppingPatience = patienceStr.toIntOrNull() ?: 0,
                  ),
                  enginePath = enginePath,
                  resumeCheckpointId = selectedCheckpointId,
                )
                activeTab = "monitor"
              },
              enabled = activeModel != null && selectedDatasetId != null && selectedFeatures.isNotEmpty() && selectedLabel.isNotBlank(),
              modifier = Modifier.fillMaxWidth().testTag("start_training_btn"),
            ) {
              Icon(Icons.Outlined.PlayArrow, contentDescription = "Start training", modifier = Modifier.size(18.dp))
              Text(" Start Model Training")
            }
          }
        }
      }

      // ============================================================
      // TAB 3: MONITOR PROGRESS, LOSS/ACC CHARTS, CHECKPOINTS, EVAL
      // ============================================================
      "monitor" -> {
        if (trainingJobs.isNotEmpty()) {
          item {
            Row(
              modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
              horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
              trainingJobs.take(8).forEach { j ->
                FilterChip(
                  selected = activeJob?.id == j.id,
                  onClick = { selectedJobId = j.id },
                  label = { Text("${j.id.takeLast(6)} (${j.status})") },
                )
              }
            }
          }
        }

        if (activeJob == null) {
          item {
            EmptyStudioState(
              icon = Icons.Outlined.ModelTraining,
              title = "No Training Runs Yet",
              hint = "Configure a model + dataset in Tab 2 and tap Start Model Training, or trigger via MCP training.start.",
            )
          }
        } else {
          val history = TrainingJsonCodec.parseMetricsHistory(activeJob.metricsHistoryJson)
          val (lossPair, accPair) = buildHistoryLossAndAcc(history)
          val progress = if (activeJob.totalEpochs > 0) activeJob.currentEpoch.toFloat() / activeJob.totalEpochs.toFloat() else 0f

          item {
            StudioCard(
              borderColor = when (activeJob.status) {
                JobStatus.RUNNING.name -> MaterialTheme.colorScheme.tertiary
                JobStatus.COMPLETED.name -> MaterialTheme.colorScheme.secondary
                JobStatus.FAILED.name -> MaterialTheme.colorScheme.error
                else -> MaterialTheme.colorScheme.outline
              },
            ) {
              Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
              ) {
                Column(modifier = Modifier.weight(1f)) {
                  Text("Job ${activeJob.id} (${activeJob.enginePath})", style = MaterialTheme.typography.titleSmall)
                  Text(
                    "Epoch ${activeJob.currentEpoch}/${activeJob.totalEpochs} • LR=${activeJob.currentLr} • Duration=${activeJob.durationMs}ms",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                  )
                }
                StatusPill(
                  label = activeJob.status,
                  color = when (activeJob.status) {
                    JobStatus.COMPLETED.name -> MaterialTheme.colorScheme.secondary
                    JobStatus.RUNNING.name -> MaterialTheme.colorScheme.tertiary
                    JobStatus.FAILED.name, JobStatus.CANCELLED.name -> MaterialTheme.colorScheme.error
                    else -> MaterialTheme.colorScheme.primary
                  },
                )
              }
              LinearProgressIndicator(progress = { progress.coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())
              Text(
                "Train Loss: ${"%.4f".format(activeJob.trainLoss)}  •  Val Loss: ${"%.4f".format(activeJob.valLoss)}  •  Val Acc: ${"%.1f".format(activeJob.valAccuracy * 100)}%",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.primary,
              )
              Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                if (activeJob.status == JobStatus.RUNNING.name && (activeJob.enginePath == "native_kotlin" || activeJob.enginePath == "burn_native")) {
                  OutlinedButton(onClick = { viewModel.pauseTrainingJob(activeJob.id) }) {
                    Icon(Icons.Outlined.Pause, contentDescription = "Pause", modifier = Modifier.size(14.dp))
                    Text(" Pause", style = MaterialTheme.typography.labelSmall)
                  }
                }
                if (activeJob.status == "PAUSED" || activeJob.status == JobStatus.CANCELLED.name) {
                  Button(onClick = { viewModel.resumeTrainingJob(activeJob.id) }) {
                    Icon(Icons.Outlined.PlayArrow, contentDescription = "Resume", modifier = Modifier.size(14.dp))
                    Text(" Resume", style = MaterialTheme.typography.labelSmall)
                  }
                }
                if (activeJob.status == JobStatus.RUNNING.name || activeJob.status == "PAUSED") {
                  Button(
                    onClick = { viewModel.stopTrainingJob(activeJob.id) },
                    colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error),
                  ) {
                    Icon(Icons.Outlined.Stop, contentDescription = "Stop", modifier = Modifier.size(14.dp))
                    Text(" Stop", style = MaterialTheme.typography.labelSmall)
                  }
                }
                OutlinedButton(onClick = { viewModel.saveManualCheckpoint(activeJob.trainingModelId, activeJob.id) }) {
                  Icon(Icons.Outlined.Save, contentDescription = "Save checkpoint", modifier = Modifier.size(14.dp))
                  Text(" Checkpoint", style = MaterialTheme.typography.labelSmall)
                }
                OutlinedButton(onClick = { viewModel.evaluateTrainingModel(activeJob.trainingModelId, datasetId = activeJob.datasetId, splitName = "test") }) {
                  Text("Eval Test", style = MaterialTheme.typography.labelSmall)
                }
              }
            }
          }

          item {
            DualMetricChartCard(
              title = "Loss Curves (Actual Execution)",
              primaryLabel = "Train Loss",
              secondaryLabel = "Val Loss",
              primaryValues = lossPair.first,
              secondaryValues = lossPair.second,
              primaryColor = MaterialTheme.colorScheme.primary,
              secondaryColor = MaterialTheme.colorScheme.tertiary,
            )
          }

          item {
            DualMetricChartCard(
              title = "Accuracy Curves (Actual Execution)",
              primaryLabel = "Train Acc",
              secondaryLabel = "Val Acc",
              primaryValues = accPair.first,
              secondaryValues = accPair.second,
              primaryColor = MaterialTheme.colorScheme.secondary,
              secondaryColor = MaterialTheme.colorScheme.primary,
            )
          }

          lastEval?.let { ev ->
            item {
              StudioCard(borderColor = MaterialTheme.colorScheme.secondary) {
                Text("Test Split Evaluation (${ev.splitName}, n=${ev.sampleCount})", style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.secondary)
                Text(
                  "Loss: ${"%.4f".format(ev.loss)}  •  Accuracy: ${"%.2f".format(ev.accuracy * 100)}%  •  MAE: ${"%.4f".format(ev.mae)}  •  RMSE: ${"%.4f".format(ev.rmse)}",
                  style = MaterialTheme.typography.bodySmall,
                )
              }
            }
          }

          item {
            CheckpointHistoryCard(
              checkpoints = modelCheckpoints,
              onLoadCheckpoint = { viewModel.loadTrainingCheckpoint(it) },
              onEvaluateCheckpoint = { ckId ->
                activeModel?.let { viewModel.evaluateTrainingModel(it.id, checkpointId = ckId, splitName = "test") }
              },
              onSelectForExport = { ckId ->
                selectedCheckpointId = ckId
                activeTab = "export"
              },
            )
          }

          item {
            StudioCard {
              Text("Execution Logs", style = MaterialTheme.typography.titleSmall)
              Text(
                activeJob.logsText.ifBlank { "(no logs yet)" },
                style = TextStyle(fontFamily = MonoFontFamily, fontSize = 10.sp, color = MaterialTheme.colorScheme.onSurface),
              )
              if (activeJob.errorTraceback.isNotBlank()) {
                Text("Error Traceback:", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.error)
                Text(
                  activeJob.errorTraceback,
                  style = TextStyle(fontFamily = MonoFontFamily, fontSize = 10.sp, color = MaterialTheme.colorScheme.error),
                )
              }
            }
          }
        }
      }

      // ============================================================
      // TAB 4: WEIGHT FILE EXPORT -> REGISTER -> INFERENCE
      // ============================================================
      "export" -> {
        item {
          StudioCard {
            SectionHeader(
              title = "Export Trained Model Weights & Bundle",
              subtitle = "Exports trained parameters to .weights.json or portable .zip bundle -> registers in Model Library",
              icon = Icons.Outlined.Upload,
            )
            if (activeModel == null) {
              Text("Select or create a trained model first.", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
            } else {
              Text(
                "Source Model: ${activeModel.name} (${activeModel.framework}, ${activeModel.architectureType})",
                style = MaterialTheme.typography.titleSmall,
                color = MaterialTheme.colorScheme.primary,
              )
              Text(
                "Target Checkpoint: ${selectedCheckpointId ?: activeModel.latestCheckpointId ?: "none (train first)"}",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
              Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                OutlinedTextField(value = exportInputName, onValueChange = { exportInputName = it }, label = { Text("Input Name") }, singleLine = true, modifier = Modifier.weight(1f))
                OutlinedTextField(value = exportShapeStr, onValueChange = { exportShapeStr = it }, label = { Text("Shape") }, singleLine = true, modifier = Modifier.weight(1f))
                OutlinedTextField(value = exportDtype, onValueChange = { exportDtype = it }, label = { Text("Dtype") }, singleLine = true, modifier = Modifier.weight(0.9f))
              }
              Text("Export Format & Acceleration Preference:", style = MaterialTheme.typography.labelMedium)
              FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf("weights_json" to "Burn Weights (.weights.json)", "bundle" to "Portable Bundle (.zip)").forEach { (fmt, lbl) ->
                  FilterChip(
                    selected = exportFormat == fmt,
                    onClick = { exportFormat = fmt },
                    label = { Text(lbl, style = MaterialTheme.typography.labelSmall) },
                  )
                }
              }
              FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf("auto" to "Auto (Vulkan Switch)", "vulkan" to "Burn Vulkan GPU", "xnnpack" to "XNNPACK CPU", "cpu_ref" to "Portable CPU").forEach { (id, lbl) ->
                  FilterChip(
                    selected = exportBackend == id,
                    onClick = { exportBackend = id },
                    label = { Text(lbl, style = MaterialTheme.typography.labelSmall) },
                  )
                }
              }
              Text(
                "Exports pure portable layer weights and Python/NumPy loader scripts directly into workspace exports/—zero external host lowering or .pte files required.",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
              Button(
                onClick = {
                  val shape = exportShapeStr.split(',').mapNotNull { it.trim().toLongOrNull() }
                    .ifEmpty { listOf(1L, activeModel.inputDim.toLong()) }
                  viewModel.exportTrainedModel(
                    trainingModelId = activeModel.id,
                    checkpointId = selectedCheckpointId,
                    inputSpec = ExportInputSpec(
                      inputName = exportInputName.ifBlank { "features" },
                      dtype = exportDtype.ifBlank { "float32" },
                      shape = shape,
                      targetBackend = exportBackend,
                      exportFormat = exportFormat,
                    ),
                    registerInLibrary = true,
                  )
                },
                enabled = !isExporting && (selectedCheckpointId != null || activeModel.latestCheckpointId != null),
                modifier = Modifier.fillMaxWidth().testTag("export_trained_model_btn"),
              ) {
                Icon(Icons.Outlined.Download, contentDescription = "Export model", modifier = Modifier.size(18.dp))
                Text(if (isExporting) " Exporting..." else " Export Weights & Register Model")
              }
            }
          }
        }

        lastExport?.let { res ->
          item {
            StudioCard(borderColor = MaterialTheme.colorScheme.secondary) {
              SectionHeader(
                title = "Export Complete: ${res.registeredModelName}",
                subtitle = "Format: ${res.artifactFormat} • Validation: ${res.validationStatus}",
                icon = Icons.Outlined.CheckCircle,
              )
              Text(
                "Artifact: ${res.artifactPath}\nPython Loader: ${res.hostAotScriptPath}",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
              res.stages.forEach { st ->
                Row(
                  modifier = Modifier.fillMaxWidth(),
                  horizontalArrangement = Arrangement.SpaceBetween,
                  verticalAlignment = Alignment.CenterVertically,
                ) {
                  Text(
                    "${st.stageNumber}. ${st.title}: ${st.detail}",
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.weight(1f),
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                  )
                  StatusPill(
                    label = st.status,
                    color = if (st.status == "OK") MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.tertiary,
                  )
                }
              }
              Button(
                onClick = onOpenInInference,
                modifier = Modifier.fillMaxWidth().testTag("open_exported_in_inference_btn"),
              ) {
                Icon(Icons.Outlined.PlayArrow, contentDescription = "Open in Inference", modifier = Modifier.size(18.dp))
                Text(" Run Exported Model in Inference Workbench")
              }
            }
          }
        }
      }
    }

    item { Spacer(Modifier.height(16.dp)) }
  }
}
