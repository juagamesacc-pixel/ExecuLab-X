package com.example.execlab.feature.models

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
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.DriveFileRenameOutline
import androidx.compose.material.icons.outlined.FileOpen
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Schema
import androidx.compose.material.icons.outlined.Science
import androidx.compose.material.icons.outlined.Speed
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
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.ModelFormat
import com.example.execlab.core.common.TensorDtype
import com.example.execlab.core.database.ModelEntity
import com.example.execlab.feature.workspace.EmptyStudioState
import com.example.execlab.feature.workspace.ExecuLabViewModel
import com.example.execlab.feature.workspace.SectionHeader
import com.example.execlab.feature.workspace.SimpleCreateDialog
import com.example.execlab.feature.workspace.StatusPill
import com.example.execlab.feature.workspace.StudioCard
import com.example.execlab.feature.workspace.formatBytes
import com.example.execlab.model.registry.InputRole
import com.example.execlab.model.registry.ModelCategory
import com.example.execlab.model.registry.ModelInputFieldSchema
import com.example.execlab.model.registry.ModelOutputFieldSchema
import com.example.execlab.model.registry.ModelSchemaCodec
import org.json.JSONArray

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ModelsScreen(
  viewModel: ExecuLabViewModel,
  onPickModelFile: () -> Unit,
  onOpenInInference: () -> Unit,
) {
  val models by viewModel.models.collectAsStateWithLifecycle()
  val files by viewModel.activeFiles.collectAsStateWithLifecycle()
  val inferenceHistory by viewModel.inferenceHistory.collectAsStateWithLifecycle()
  val benchmarks by viewModel.benchmarks.collectAsStateWithLifecycle()

  var renameTargetId by remember { mutableStateOf<String?>(null) }
  var schemaTargetModel by remember { mutableStateOf<ModelEntity?>(null) }

  val workspaceModelFiles = files.filter {
    !it.isDirectory && (it.name.endsWith(".weights.json") || it.name.endsWith(".json") || it.name.endsWith(".zip") || it.name.endsWith(".npy"))
  }

  LazyColumn(
    modifier = Modifier
      .fillMaxSize()
      .testTag("models_screen"),
    contentPadding = PaddingValues(12.dp),
    verticalArrangement = Arrangement.spacedBy(10.dp),
  ) {
    item {
      StudioCard {
        SectionHeader(
          title = "Model Registry & Schema Studio",
          subtitle = "Import Burn model weights (.weights.json) or bundles (.zip), configure schemas & benchmark",
          icon = Icons.Outlined.Science,
          trailing = {
            Button(
              onClick = onPickModelFile,
              modifier = Modifier.testTag("import_model_btn"),
            ) {
              Icon(Icons.Outlined.FileOpen, contentDescription = "Import model", modifier = Modifier.size(16.dp))
              Text(" Import", style = MaterialTheme.typography.labelMedium)
            }
          },
        )
        if (workspaceModelFiles.isNotEmpty()) {
          Text("Workspace Model Candidates:", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
          FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            workspaceModelFiles.forEach { f ->
              OutlinedButton(onClick = { viewModel.importWorkspaceArtifactAsModel(f.relativePath) }) {
                Text("+ Register ${f.name}", style = MaterialTheme.typography.labelMedium)
              }
            }
          }
        }
      }
    }

    if (models.isEmpty()) {
      item {
        EmptyStudioState(
          icon = Icons.Outlined.Memory,
          title = "No Models Registered",
          hint = "Train & export a Burn model in Training Lab or import a .weights.json / .zip bundle from your device or workspace.",
        )
      }
    }

    items(models, key = { it.id }) { m ->
      val isRunnable = m.format == ModelFormat.BURN_WEIGHTS.wireName || m.format == ModelFormat.MODEL_BUNDLE.wireName
      val isLoaded = m.loadStatus == "LOADED"
      val meta = remember(m.exportMetadataJson) { ModelSchemaCodec.parseExportMeta(m.exportMetadataJson) }
      val inputs = remember(m.inputSchemasJson) { ModelSchemaCodec.parseInputSchemas(m.inputSchemasJson) }
      val outputs = remember(m.outputSchemasJson) { ModelSchemaCodec.parseOutputSchemas(m.outputSchemasJson) }
      val modelRuns = inferenceHistory.filter { it.modelId == m.id }
      val modelBmks = benchmarks.filter { it.modelId == m.id }
      val supportedBackends = remember(m.supportedBackendsJson) {
        runCatching {
          val arr = JSONArray(m.supportedBackendsJson)
          List(arr.length()) { arr.getString(it) }
        }.getOrDefault(emptyList())
      }

      StudioCard(
        borderColor = if (isLoaded) MaterialTheme.colorScheme.secondary.copy(alpha = 0.65f) else MaterialTheme.colorScheme.outline,
      ) {
        Row(
          modifier = Modifier.fillMaxWidth(),
          horizontalArrangement = Arrangement.SpaceBetween,
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Column(modifier = Modifier.weight(1f)) {
            Text(m.name, style = MaterialTheme.typography.titleMedium)
            Text(
              "${m.format} • ${formatBytes(m.fileSizeBytes)} • rev ${m.revision} (${m.lastModifiedBy})",
              style = MaterialTheme.typography.labelSmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
          StatusPill(
            label = m.validationStatus,
            color = if (m.validationStatus.startsWith("VALID")) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.tertiary,
          )
        }

        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
          StatusPill(label = meta.category.label, color = MaterialTheme.colorScheme.primary)
          StatusPill(
            label = if (meta.schemaSource == "configured") "Schema: Configured" else "Schema: Unavailable",
            color = if (meta.schemaSource == "configured") MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.tertiary,
          )
          if (modelRuns.isNotEmpty()) {
            StatusPill(label = "${modelRuns.size} run(s)", color = MaterialTheme.colorScheme.primary)
          }
        }

        Text(m.description, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(
          "Inputs: ${inputs.joinToString { "${it.name}(${it.role.wireName}:${it.dtype.wireName}${it.shape})" }}",
          style = MaterialTheme.typography.labelSmall,
          color = MaterialTheme.colorScheme.onSurface,
        )
        Text(
          "Outputs: ${outputs.joinToString { "${it.name}(${it.role}:${it.dtype.wireName}${it.shape})" }}",
          style = MaterialTheme.typography.labelSmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
          "Model Supported: ${supportedBackends.ifEmpty { listOf("none") }.joinToString()} | Selected: ${m.selectedBackend}" +
            (modelRuns.firstOrNull()?.let { " | Last Actual: ${it.actualBackend} (${"%.2f".format(it.latencyMs)} ms)" } ?: "") +
            (modelBmks.firstOrNull()?.let { " | Median Bmk: ${"%.2f".format(it.medianLatencyMs)} ms" } ?: ""),
          style = MaterialTheme.typography.labelSmall,
          color = MaterialTheme.colorScheme.primary,
        )

        // Backend selection chips
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          listOf(BackendType.AUTO, BackendType.XNNPACK, BackendType.VULKAN, BackendType.CPU_REFERENCE).forEach { b ->
            FilterChip(
              selected = m.selectedBackend == b.wireName,
              onClick = { viewModel.updateModelBackend(m.id, b) },
              label = { Text(b.wireName.uppercase(), style = MaterialTheme.typography.labelSmall) },
            )
          }
        }

        FlowRow(
          horizontalArrangement = Arrangement.spacedBy(6.dp),
          verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
          OutlinedButton(onClick = { viewModel.validateModel(m.id) }) {
            Icon(Icons.Outlined.CheckCircle, contentDescription = "Validate", modifier = Modifier.size(15.dp))
            Text(" Validate", style = MaterialTheme.typography.labelMedium)
          }
          OutlinedButton(
            onClick = { schemaTargetModel = m },
            modifier = Modifier.testTag("configure_schema_btn_${m.id}"),
          ) {
            Icon(Icons.Outlined.Schema, contentDescription = "Configure schema", modifier = Modifier.size(15.dp))
            Text(" Schema", style = MaterialTheme.typography.labelMedium)
          }
          if (isRunnable) {
            Button(
              onClick = { if (isLoaded) viewModel.unloadModel(m.id) else viewModel.loadModel(m.id) },
            ) {
              Text(if (isLoaded) "Unload" else "Load", style = MaterialTheme.typography.labelMedium)
            }
            OutlinedButton(
              onClick = {
                viewModel.selectModelForInference(m.id)
                onOpenInInference()
              },
            ) {
              Icon(Icons.Outlined.PlayArrow, contentDescription = "Open in inference", modifier = Modifier.size(15.dp))
              Text(" Infer", style = MaterialTheme.typography.labelMedium)
            }
            OutlinedButton(
              onClick = { viewModel.runBenchmarkJob(m.id, "forward", listOf(BackendType.XNNPACK, BackendType.VULKAN)) },
            ) {
              Icon(Icons.Outlined.Speed, contentDescription = "Benchmark", modifier = Modifier.size(15.dp))
              Text(" Bench", style = MaterialTheme.typography.labelMedium)
            }
          }
          IconButton(onClick = { renameTargetId = m.id }, modifier = Modifier.minimumInteractiveComponentSize()) {
            Icon(Icons.Outlined.DriveFileRenameOutline, contentDescription = "Rename model")
          }
          IconButton(onClick = { viewModel.duplicateModelMetadata(m.id) }, modifier = Modifier.minimumInteractiveComponentSize()) {
            Icon(Icons.Outlined.ContentCopy, contentDescription = "Duplicate metadata")
          }
          IconButton(onClick = { viewModel.removeModel(m.id) }, modifier = Modifier.minimumInteractiveComponentSize()) {
            Icon(Icons.Outlined.Delete, contentDescription = "Remove model", tint = MaterialTheme.colorScheme.error)
          }
        }
      }
    }

    item { Spacer(Modifier.height(16.dp)) }
  }

  renameTargetId?.let { targetId ->
    val currentName = models.firstOrNull { it.id == targetId }?.name ?: ""
    SimpleCreateDialog(
      title = "Rename Model",
      label = "Model Display Name",
      initial = currentName,
      onDismiss = { renameTargetId = null },
      onConfirm = { newName ->
        viewModel.renameModel(targetId, newName)
        renameTargetId = null
      },
    )
  }

  schemaTargetModel?.let { target ->
    ConfigureModelSchemaDialog(
      model = target,
      onDismiss = { schemaTargetModel = null },
      onSave = { category, inputs, outputs ->
        viewModel.updateModelSchema(target.id, category, inputs, outputs)
        schemaTargetModel = null
      },
    )
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ConfigureModelSchemaDialog(
  model: ModelEntity,
  onDismiss: () -> Unit,
  onSave: (ModelCategory, List<ModelInputFieldSchema>, List<ModelOutputFieldSchema>) -> Unit,
) {
  val initialMeta = remember(model.id) { ModelSchemaCodec.parseExportMeta(model.exportMetadataJson) }
  val initialInputs = remember(model.id) { ModelSchemaCodec.parseInputSchemas(model.inputSchemasJson) }
  val initialOutputs = remember(model.id) { ModelSchemaCodec.parseOutputSchemas(model.outputSchemasJson) }

  var category by remember { mutableStateOf(initialMeta.category) }
  val firstIn = initialInputs.firstOrNull() ?: ModelInputFieldSchema("input_0")
  val firstOut = initialOutputs.firstOrNull() ?: ModelOutputFieldSchema("output_0")

  var inputName by remember { mutableStateOf(firstIn.name) }
  var inputRole by remember { mutableStateOf(firstIn.role) }
  var inputDtype by remember { mutableStateOf(firstIn.dtype) }
  var inputShapeText by remember { mutableStateOf(firstIn.shape.joinToString(",")) }
  var inputPreprocessing by remember { mutableStateOf(firstIn.preprocessing) }
  var outputRole by remember { mutableStateOf(firstOut.role) }
  var labelsText by remember { mutableStateOf(firstOut.labels.joinToString(", ")) }

  AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text("Configure I/O Schema: ${model.name}", style = MaterialTheme.typography.titleMedium) },
    text = {
      Column(
        modifier = Modifier.verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(8.dp),
      ) {
        Text("Model Archetype Preset", style = MaterialTheme.typography.labelMedium)
        Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          ModelCategory.entries.forEach { cat ->
            FilterChip(
              selected = category == cat,
              onClick = {
                category = cat
                val (ins, outs) = ModelSchemaCodec.buildPresetSchemas(cat)
                ins.firstOrNull()?.let { f ->
                  inputName = f.name
                  inputRole = f.role
                  inputDtype = f.dtype
                  inputShapeText = f.shape.joinToString(",")
                  inputPreprocessing = f.preprocessing
                }
                outs.firstOrNull()?.let { o ->
                  outputRole = o.role
                  labelsText = o.labels.joinToString(", ")
                }
              },
              label = { Text(cat.label, style = MaterialTheme.typography.labelSmall) },
            )
          }
        }
        OutlinedTextField(
          value = inputName,
          onValueChange = { inputName = it },
          label = { Text("Primary Input Name") },
          singleLine = true,
          modifier = Modifier.fillMaxWidth(),
        )
        Text("Input Semantic Role", style = MaterialTheme.typography.labelMedium)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          InputRole.entries.forEach { r ->
            FilterChip(
              selected = inputRole == r,
              onClick = { inputRole = r },
              label = { Text(r.wireName, style = MaterialTheme.typography.labelSmall) },
            )
          }
        }
        Text("Input Dtype", style = MaterialTheme.typography.labelMedium)
        Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          listOf(TensorDtype.FLOAT32, TensorDtype.INT64, TensorDtype.INT32, TensorDtype.UINT8, TensorDtype.BOOL).forEach { dt ->
            FilterChip(
              selected = inputDtype == dt,
              onClick = { inputDtype = dt },
              label = { Text(dt.wireName, style = MaterialTheme.typography.labelSmall) },
            )
          }
        }
        OutlinedTextField(
          value = inputShapeText,
          onValueChange = { inputShapeText = it },
          label = { Text("Input Shape (comma separated, e.g. 1,3,224,224)") },
          singleLine = true,
          modifier = Modifier.fillMaxWidth(),
        )
        OutlinedTextField(
          value = inputPreprocessing,
          onValueChange = { inputPreprocessing = it },
          label = { Text("Preprocessing (none | zero_one | neg_one_one | imagenet | ascii_tokens | hash_tokens)") },
          singleLine = true,
          modifier = Modifier.fillMaxWidth(),
        )
        OutlinedTextField(
          value = labelsText,
          onValueChange = { labelsText = it },
          label = { Text("Optional Class Labels (comma separated)") },
          modifier = Modifier.fillMaxWidth(),
        )
      }
    },
    confirmButton = {
      Button(onClick = {
        val parsedShape = inputShapeText.split(',').mapNotNull { it.trim().toLongOrNull() }.filter { it > 0L }
          .ifEmpty { listOf(1L, 4L) }
        val labels = labelsText.split(',').map { it.trim() }.filter { it.isNotEmpty() }
        val inList = listOf(
          ModelInputFieldSchema(
            name = inputName.ifBlank { "input_0" },
            role = inputRole,
            dtype = inputDtype,
            shape = parsedShape,
            dynamic = true,
            preprocessing = inputPreprocessing.ifBlank { "none" },
          )
        )
        val outList = listOf(
          ModelOutputFieldSchema(
            name = firstOut.name,
            role = outputRole,
            dtype = firstOut.dtype,
            shape = firstOut.shape,
            labels = labels,
          )
        )
        onSave(category, inList, outList)
      }) {
        Text("Save Schema")
      }
    },
    dismissButton = {
      TextButton(onClick = onDismiss) { Text("Cancel") }
    },
  )
}
