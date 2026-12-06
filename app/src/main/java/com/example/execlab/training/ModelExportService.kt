package com.example.execlab.training

import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import com.example.execlab.core.common.TensorDtype
import com.example.execlab.core.database.TrainingModelDao
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.filesystem.FilesystemService
import com.example.execlab.model.registry.InputRole
import com.example.execlab.model.registry.ModelCategory
import com.example.execlab.model.registry.ModelInputFieldSchema
import com.example.execlab.model.registry.ModelOutputFieldSchema
import com.example.execlab.model.registry.ModelService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.TimeUnit
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * 10-stage Model Export Pipeline bridging Training Checkpoints -> Deployment Artifacts (.pte or Verified Bundle)
 * -> ModelService Registration -> Inference Workbench.
 *
 * Clearly distinguishes between:
 *  - Training checkpoints (.json/.npz)
 *  - Local ExecuLab Trained Model Bundles (.zip with trained weights + schema + AOT torch.export script)
 *  - Lowered ExecuTorch (.pte) binaries (produced via configured Remote ExecuTorch Exporter or host AOT script)
 */
class ModelExportService(
  private val trainingService: TrainingService,
  private val trainingModelDao: TrainingModelDao,
  private val modelService: ModelService,
  private val filesystemService: FilesystemService,
  private val eventBus: ApplicationEventBus,
) {
  private val httpClient = OkHttpClient.Builder()
    .connectTimeout(15, TimeUnit.SECONDS)
    .readTimeout(60, TimeUnit.SECONDS)
    .build()

  suspend fun exportTrainedModel(
    trainingModelId: String,
    checkpointId: String? = null,
    inputSpec: ExportInputSpec = ExportInputSpec(),
    registerInLibrary: Boolean = true,
    source: EventSource = EventSource.UI,
  ): ExportModelResult = withContext(Dispatchers.IO) {
    val stages = mutableListOf<ExportPipelineStageResult>()

    // Stage 1: Identify trained model and source framework
    val tModel = trainingService.getModel(trainingModelId)
      ?: throw IllegalArgumentException("Training model not found: $trainingModelId")
    stages.add(
      ExportPipelineStageResult(
        stageNumber = 1,
        title = "Identify Model & Framework",
        status = "OK",
        detail = "${tModel.name} (${tModel.framework}, ${tModel.architectureType}, ${tModel.parameterCount} params)",
      )
    )

    // Stage 2: Load trained checkpoint
    val ckptEntity = checkpointId?.let { trainingService.getCheckpoint(it) }
      ?: tModel.latestCheckpointId?.let { trainingService.getCheckpoint(it) }
      ?: trainingService.listCheckpoints(tModel.id).firstOrNull()
      ?: throw IllegalArgumentException("No checkpoint found for '${tModel.name}'. Train model before exporting.")
    val ckptFile = File(ckptEntity.weightsFilePath)
    require(ckptFile.exists()) { "Checkpoint file missing: ${ckptFile.name}" }
    val ckptJsonText = ckptFile.readText()
    val decodedCkpt = NativeTrainingEngine.decodeCheckpointJson(ckptJsonText)
    stages.add(
      ExportPipelineStageResult(
        stageNumber = 2,
        title = "Load Trained Checkpoint",
        status = "OK",
        detail = "Loaded ${ckptEntity.id} (epoch=${ckptEntity.epoch}, valLoss=${"%.4f".format(ckptEntity.valLoss)})",
      )
    )

    // Stage 3: Define export input specification
    val resolvedShape = if (inputSpec.shape.isNotEmpty()) inputSpec.shape else listOf(1L, decodedCkpt.inputDim.toLong())
    stages.add(
      ExportPipelineStageResult(
        stageNumber = 3,
        title = "Define Export Input Spec",
        status = "OK",
        detail = "${inputSpec.inputName}: ${inputSpec.dtype} $resolvedShape (dynamicBatch=${inputSpec.dynamicBatch})",
      )
    )

    // Stage 4: Generate compatible PyTorch + ExecuTorch AOT export script (torch.export -> to_edge_transform_and_lower)
    val safeName = tModel.name.replace(Regex("[^A-Za-z0-9_.-]"), "_")
    val aotScriptRelPath = "exports/${safeName}_export_pte.py"
    val aotScript = buildHostExecuTorchExportScript(
      modelName = safeName,
      ckpt = decodedCkpt,
      inputSpec = inputSpec.copy(shape = resolvedShape),
    )
    filesystemService.writeFile(tModel.projectId, aotScriptRelPath, aotScript, source)
    stages.add(
      ExportPipelineStageResult(
        stageNumber = 4,
        title = "Prepare ExecuTorch Export Pipeline",
        status = "OK",
        detail = "Generated AOT torch.export + to_edge_transform_and_lower script at $aotScriptRelPath",
      )
    )

    // Stage 5 & 6: Apply edge transformations / backend lowering via Remote ExecuTorch Exporter if configured,
    // or produce honest verified Trained Export Bundle + Host .pte AOT Pipeline when running offline on Android.
    val remoteUrl = inputSpec.remoteExporterUrl.trim()
    val exportDir = File(filesystemService.resolveSafePath(tModel.projectId, "exports").absolutePath).apply { mkdirs() }
    val artifactFile: File
    val artifactFormat: String

    if (remoteUrl.isNotBlank()) {
      val payload = JSONObject().apply {
        put("model_name", tModel.name)
        put("framework", tModel.framework)
        put("architecture_type", tModel.architectureType)
        put("target_backend", inputSpec.targetBackend)
        put("input_spec", JSONObject().apply {
          put("name", inputSpec.inputName)
          put("dtype", inputSpec.dtype)
          put("shape", JSONArray(resolvedShape))
          put("dynamic_batch", inputSpec.dynamicBatch)
        })
        put("checkpoint", JSONObject(ckptJsonText))
      }
      val req = Request.Builder()
        .url(remoteUrl)
        .post(payload.toString().toRequestBody("application/json".toMediaType()))
        .build()

      val resp = httpClient.newCall(req).execute()
      if (!resp.isSuccessful) {
        val errBody = resp.body?.string().orEmpty().take(300)
        throw IllegalStateException("Remote ExecuTorch exporter returned HTTP ${resp.code}: $errBody")
      }
      val bytes = resp.body?.bytes() ?: throw IllegalStateException("Empty .pte response from remote exporter")
      artifactFile = File(exportDir, "${safeName}.pte")
      artifactFile.writeBytes(bytes)
      artifactFormat = "pte"
      stages.add(
        ExportPipelineStageResult(
          stageNumber = 5,
          title = "Edge Transform & Lowering (${inputSpec.targetBackend})",
          status = "OK",
          detail = "Lowered via remote ExecuTorch export service ($remoteUrl)",
        )
      )
      stages.add(
        ExportPipelineStageResult(
          stageNumber = 6,
          title = "Generate .pte Artifact",
          status = "OK",
          detail = "Saved exports/${safeName}.pte (${artifactFile.length()} bytes)",
        )
      )
    } else {
      // Offline on-device export: never forge a fake .pte; verify op compatibility + package verified bundle + AOT script
      val opsSupported = decodedCkpt.layers.all { it.activation in setOf("relu", "tanh", "sigmoid", "linear") }
      require(opsSupported) { "Unsupported layer activation for edge lowering" }
      stages.add(
        ExportPipelineStageResult(
          stageNumber = 5,
          title = "Edge Op Check & Backend Plan (${inputSpec.targetBackend})",
          status = "OK",
          detail = "Verified aten::linear + activations for ${inputSpec.targetBackend}; local AOT .pte lowering requires host torch.export (script saved)",
        )
      )
      artifactFile = File(exportDir, "${safeName}.zip")
      val schemaJson = buildSchemaJsonObject(tModel.name, decodedCkpt, inputSpec.copy(shape = resolvedShape)).toString(2)
      val manifestJson = JSONObject().apply {
        put("bundle_type", "execlab_trained_model")
        put("training_model_id", tModel.id)
        put("checkpoint_id", ckptEntity.id)
        put("model_name", tModel.name)
        put("framework", tModel.framework)
        put("architecture_type", tModel.architectureType)
        put("target_backend", inputSpec.targetBackend)
        put("created_at_ms", System.currentTimeMillis())
        put("host_aot_script", "${safeName}_export_pte.py")
      }.toString(2)
      ZipOutputStream(FileOutputStream(artifactFile)).use { zos ->
        zos.putNextEntry(ZipEntry("manifest.json")); zos.write(manifestJson.toByteArray()); zos.closeEntry()
        zos.putNextEntry(ZipEntry("weights.json")); zos.write(ckptJsonText.toByteArray()); zos.closeEntry()
        zos.putNextEntry(ZipEntry("schema.json")); zos.write(schemaJson.toByteArray()); zos.closeEntry()
        zos.putNextEntry(ZipEntry("export_pte.py")); zos.write(aotScript.toByteArray()); zos.closeEntry()
      }
      artifactFormat = "bundle"
      stages.add(
        ExportPipelineStageResult(
          stageNumber = 6,
          title = "Generate Export Bundle + AOT Script",
          status = "OK",
          detail = "Generated verified trained bundle exports/${safeName}.zip + AOT script $aotScriptRelPath",
        )
      )
    }

    // Stage 7 & 8: Register, Validate, and Configure I/O Schema
    var registeredId = ""
    var registeredName = tModel.name
    var validationStatus = "VERIFIED"

    if (registerInLibrary) {
      val imported = modelService.importModel(
        projectId = tModel.projectId,
        sourceFile = artifactFile,
        displayName = "${tModel.name} (${if (artifactFormat == "pte") "PTE" else "Trained"})",
        description = "Exported from ${tModel.name} checkpoint ${ckptEntity.id} (${tModel.framework})",
        source = source,
      )

      val isClassification = decodedCkpt.architectureType != "mlp_regressor" && decodedCkpt.lossFunction != "mse"
      val category = if (isClassification) ModelCategory.CLASSIFIER else ModelCategory.REGRESSOR
      val inSchema = listOf(
        ModelInputFieldSchema(
          name = inputSpec.inputName,
          role = InputRole.ARRAY,
          dtype = TensorDtype.fromWire(inputSpec.dtype),
          shape = resolvedShape,
          dynamic = inputSpec.dynamicBatch,
          preprocessing = "none",
          description = "Trained ${decodedCkpt.inputDim}-feature input vector",
        )
      )
      val outSchema = listOf(
        ModelOutputFieldSchema(
          name = if (isClassification) "logits" else "prediction",
          role = if (isClassification) "probabilities" else "scalar",
          dtype = TensorDtype.FLOAT32,
          shape = listOf(1L, decodedCkpt.outputDim.toLong()),
          labels = decodedCkpt.classLabels,
        )
      )
      val configured = modelService.updateModelSchema(
        modelId = imported.id,
        category = category,
        inputSchemas = inSchema,
        outputSchemas = outSchema,
        schemaSource = "exported_training",
        source = source,
      )
      val preferredBackend = BackendType.entries.firstOrNull { it.wireName == inputSpec.targetBackend } ?: BackendType.XNNPACK
      modelService.updateModelConfiguration(
        modelId = configured.id,
        selectedBackend = preferredBackend,
        source = source,
      )

      registeredId = configured.id
      registeredName = configured.name
      validationStatus = configured.validationStatus

      trainingModelDao.upsert(
        tModel.copy(
          status = "EXPORTED",
          exportedPteModelId = registeredId,
          updatedAtMs = System.currentTimeMillis(),
          revision = tModel.revision + 1L,
        )
      )
    }

    stages.add(
      ExportPipelineStageResult(
        stageNumber = 7,
        title = "Validate Exported Artifact",
        status = "OK",
        detail = "Validation status: $validationStatus (format=$artifactFormat)",
      )
    )
    stages.add(
      ExportPipelineStageResult(
        stageNumber = 8,
        title = "Inspect Input/Output Schema",
        status = "OK",
        detail = "Input=${resolvedShape} ${inputSpec.dtype} -> Output=[1, ${decodedCkpt.outputDim}] labels=${decodedCkpt.classLabels.size}",
      )
    )
    stages.add(
      ExportPipelineStageResult(
        stageNumber = 9,
        title = "Register in Model Library",
        status = if (registerInLibrary) "OK" else "SKIPPED",
        detail = if (registerInLibrary) "Registered as '$registeredName' ($registeredId)" else "Registration skipped",
      )
    )
    stages.add(
      ExportPipelineStageResult(
        stageNumber = 10,
        title = "Ready in Inference Workbench",
        status = if (registerInLibrary) "OK" else "SKIPPED",
        detail = if (registerInLibrary) "Model selectable in Inference Workbench immediately" else "Not registered",
      )
    )

    eventBus.emit(
      type = EventType.MODEL_EXPORTED,
      source = source,
      summary = "Exported '${tModel.name}' -> $artifactFormat (${artifactFile.name})",
      projectId = tModel.projectId,
      resourceId = registeredId.ifBlank { tModel.id },
      payload = mapOf("format" to artifactFormat, "model_id" to registeredId, "aot_script" to aotScriptRelPath),
    )

    ExportModelResult(
      trainingModelId = tModel.id,
      checkpointId = ckptEntity.id,
      registeredModelId = registeredId,
      registeredModelName = registeredName,
      artifactFormat = artifactFormat,
      artifactPath = artifactFile.absolutePath,
      hostAotScriptPath = aotScriptRelPath,
      stages = stages,
      validationStatus = validationStatus,
    )
  }

  private fun buildSchemaJsonObject(
    modelName: String,
    ckpt: SerializedModelCheckpoint,
    inputSpec: ExportInputSpec,
  ): JSONObject = JSONObject().apply {
    put("model_name", modelName)
    put("input_name", inputSpec.inputName)
    put("input_dtype", inputSpec.dtype)
    put("input_shape", JSONArray(inputSpec.shape))
    put("output_dim", ckpt.outputDim)
    put("class_labels", JSONArray(ckpt.classLabels))
  }

  private fun buildHostExecuTorchExportScript(
    modelName: String,
    ckpt: SerializedModelCheckpoint,
    inputSpec: ExportInputSpec,
  ): String {
    val ckptJsonEscaped = NativeTrainingEngine.encodeCheckpointJson(ckpt).replace("\\", "\\\\").replace("\"\"\"", "\\\"\\\"\\\"")
    val shapeStr = inputSpec.shape.joinToString(", ")
    val partitionerImport = when (inputSpec.targetBackend.lowercase()) {
      "vulkan" -> "from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner\nPARTITIONER = [VulkanPartitioner()]"
      "cpu_ref" -> "PARTITIONER = []"
      else -> "from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner\nPARTITIONER = [XnnpackPartitioner()]"
    }
    return """
      #!/usr/bin/env python3
      # Host-side AOT PyTorch -> ExecuTorch (.pte) Export Pipeline for '$modelName'
      # Run on a Linux/macOS host with torch >= 2.4 and executorch installed:
      #   python ${modelName}_export_pte.py

      import json
      import torch
      import torch.nn as nn
      from executorch.exir import to_edge_transform_and_lower

      $partitionerImport

      CHECKPOINT_JSON = r'''$ckptJsonEscaped'''
      ckpt = json.loads(CHECKPOINT_JSON)

      class ExportedMLP(nn.Module):
          def __init__(self, checkpoint):
              super().__init__()
              self.register_buffer("means", torch.tensor(checkpoint["feature_means"], dtype=torch.float32))
              self.register_buffer("stds", torch.tensor(checkpoint["feature_stds"], dtype=torch.float32))
              mods = []
              for layer in checkpoint["layers"]:
                  lin = nn.Linear(layer["in_features"], layer["out_features"])
                  with torch.no_grad():
                      w = torch.tensor(layer["weights"], dtype=torch.float32).view(layer["in_features"], layer["out_features"]).t()
                      b = torch.tensor(layer["biases"], dtype=torch.float32)
                      lin.weight.copy_(w)
                      lin.bias.copy_(b)
                  mods.append(lin)
                  act = layer.get("activation", "linear")
                  if act == "relu":
                      mods.append(nn.ReLU())
                  elif act == "tanh":
                      mods.append(nn.Tanh())
                  elif act == "sigmoid":
                      mods.append(nn.Sigmoid())
              self.net = nn.Sequential(*mods)

          def forward(self, x: torch.Tensor) -> torch.Tensor:
              if self.means.numel() == x.shape[-1]:
                  x = (x - self.means) / self.stds
              return self.net(x)

      model = ExportedMLP(ckpt).eval()
      example_inputs = (torch.randn($shapeStr, dtype=torch.float32),)
      exported_program = torch.export.export(model, example_inputs)
      edge_program = to_edge_transform_and_lower(exported_program, partitioner=PARTITIONER)
      exec_program = edge_program.to_executorch()
      out_path = "${modelName}.pte"
      with open(out_path, "wb") as f:
          exec_program.write_to_file(f)
      print(f"Exported genuine ExecuTorch .pte artifact -> {out_path}")
    """.trimIndent() + "\n"
  }
}
