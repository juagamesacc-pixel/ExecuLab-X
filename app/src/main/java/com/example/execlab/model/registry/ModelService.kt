package com.example.execlab.model.registry

import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import com.example.execlab.core.common.ModelFormat
import com.example.execlab.core.common.ModelLoadStatus
import com.example.execlab.core.common.RevisionConflictException
import com.example.execlab.core.common.TensorDtype
import com.example.execlab.core.database.ModelDao
import com.example.execlab.core.database.ModelEntity
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.filesystem.FilesystemService
import com.example.execlab.runtime.ComputeRuntimeEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

class ModelService(
  private val modelDao: ModelDao,
  private val filesystemService: FilesystemService,
  private val runtimeEngine: ComputeRuntimeEngine,
  private val eventBus: ApplicationEventBus,
) {
  private val mutex = Mutex()

  suspend fun listModels(): List<ModelEntity> = modelDao.getAll()

  suspend fun getModel(modelIdOrName: String): ModelEntity? =
    modelDao.getById(modelIdOrName) ?: modelDao.getByName(modelIdOrName)

  suspend fun importModel(
    projectId: String,
    sourceFile: File,
    displayName: String? = null,
    description: String = "",
    source: EventSource = EventSource.UI,
  ): ModelEntity = withContext(Dispatchers.IO) {
    mutex.withLock {
      require(sourceFile.exists() && sourceFile.isFile) { "Model source file not found: ${sourceFile.absolutePath}" }
      val id = IdGenerator.newId("mdl")
      val ext = sourceFile.extension.lowercase().ifEmpty { "bin" }
      val destFile = File(filesystemService.modelsRoot, "$id.$ext")
      sourceFile.copyTo(destFile, overwrite = true)

      val report = runtimeEngine.validateArtifact(destFile)
      val name = displayName?.trim()?.ifEmpty { null } ?: sourceFile.nameWithoutExtension
      val defaultIn = listOf(ModelInputFieldSchema("input_0", InputRole.TENSOR, TensorDtype.FLOAT32, listOf(1L, 4L), dynamic = true))
      val defaultOut = listOf(ModelOutputFieldSchema("output_0", "tensor", TensorDtype.FLOAT32, listOf(1L, 4L)))

      val entity = ModelEntity(
        id = id,
        projectId = projectId,
        name = name,
        artifactPath = destFile.absolutePath,
        format = report.format.wireName,
        fileSizeBytes = destFile.length(),
        sha256 = filesystemService.sha256Hex(destFile),
        importedAtMs = System.currentTimeMillis(),
        runtimeVersion = "Burn 0.22 + XNNPACK (arm64-v8a)",
        exportMetadataJson = JSONObject().apply {
          put("validationNote", report.headerNote)
          put("directlyExecutable", report.format.directlyExecutable)
          put("schemaSource", "inferred")
          put("category", ModelCategory.GENERAL.wireName)
          put("schemaNote", "Burn weight / bundle artifact ready for Vulkan WGPU or XNNPACK execution.")
        }.toString(),
        methodsJson = JSONArray(report.detectedMethods).toString(),
        inputSchemasJson = ModelSchemaCodec.encodeInputSchemas(defaultIn),
        outputSchemasJson = ModelSchemaCodec.encodeOutputSchemas(defaultOut),
        supportedBackendsJson = JSONArray(report.supportedBackends.map { it.wireName }).toString(),
        selectedBackend = BackendType.AUTO.wireName,
        loadStatus = ModelLoadStatus.UNLOADED.name,
        validationStatus = report.validationStatus.name,
        description = description.ifBlank { report.headerNote },
        lastModifiedBy = source.wireName,
        revision = 1L,
      )
      modelDao.upsert(entity)
      eventBus.emit(
        type = EventType.MODEL_IMPORTED,
        source = source,
        summary = "Imported model '$name' (${report.format.displayName})",
        projectId = projectId,
        resourceId = id,
        revision = 1L,
        payload = mapOf("format" to report.format.wireName, "validation" to report.validationStatus.name),
      )
      entity
    }
  }

  suspend fun validateModel(modelId: String, source: EventSource = EventSource.UI): ModelEntity =
    withContext(Dispatchers.IO) {
      val current = getModel(modelId) ?: throw IllegalArgumentException("Model not found: $modelId")
      val report = runtimeEngine.validateArtifact(File(current.artifactPath))
      val updated = current.copy(
        format = report.format.wireName,
        validationStatus = report.validationStatus.name,
        methodsJson = JSONArray(report.detectedMethods).toString(),
        supportedBackendsJson = JSONArray(report.supportedBackends.map { it.wireName }).toString(),
        exportMetadataJson = JSONObject().apply {
          put("validationNote", report.headerNote)
          put("directlyExecutable", report.format.directlyExecutable)
        }.toString(),
        lastModifiedBy = source.wireName,
        revision = current.revision + 1L,
      )
      modelDao.upsert(updated)
      eventBus.emit(
        type = EventType.MODEL_VALIDATED,
        source = source,
        summary = "Validated '${updated.name}': ${updated.validationStatus}",
        projectId = updated.projectId,
        resourceId = updated.id,
        revision = updated.revision,
      )
      updated
    }

  suspend fun loadModel(modelId: String, source: EventSource = EventSource.UI): ModelEntity =
    withContext(Dispatchers.IO) {
      val current = getModel(modelId) ?: throw IllegalArgumentException("Model not found: $modelId")
      if (current.format != ModelFormat.BURN_WEIGHTS.wireName && current.format != ModelFormat.MODEL_BUNDLE.wireName) {
        throw IllegalStateException("Cannot load non-executable artifact (${current.format}); export to Burn weights JSON or bundle first.")
      }
      val (_, methods) = runtimeEngine.loadModel(current.id, current.artifactPath)
      val updated = current.copy(
        loadStatus = ModelLoadStatus.LOADED.name,
        methodsJson = JSONArray(methods).toString(),
        lastModifiedBy = source.wireName,
        revision = current.revision + 1L,
      )
      modelDao.upsert(updated)
      eventBus.emit(
        type = EventType.MODEL_LOADED,
        source = source,
        summary = "Loaded '${updated.name}' (${methods.size} method(s))",
        projectId = updated.projectId,
        resourceId = updated.id,
        revision = updated.revision,
      )
      updated
    }

  suspend fun unloadModel(modelId: String, source: EventSource = EventSource.UI): ModelEntity =
    withContext(Dispatchers.IO) {
      val current = getModel(modelId) ?: throw IllegalArgumentException("Model not found: $modelId")
      runtimeEngine.unloadModel(current.id)
      val updated = current.copy(
        loadStatus = ModelLoadStatus.UNLOADED.name,
        lastModifiedBy = source.wireName,
        revision = current.revision + 1L,
      )
      modelDao.upsert(updated)
      eventBus.emit(
        type = EventType.MODEL_UNLOADED,
        source = source,
        summary = "Unloaded '${updated.name}'",
        projectId = updated.projectId,
        resourceId = updated.id,
        revision = updated.revision,
      )
      updated
    }

  suspend fun updateModelConfiguration(
    modelId: String,
    selectedBackend: BackendType? = null,
    newName: String? = null,
    description: String? = null,
    inputSchemasJson: String? = null,
    expectedRevision: Long? = null,
    source: EventSource = EventSource.UI,
  ): ModelEntity = mutex.withLock {
    val current = getModel(modelId) ?: throw IllegalArgumentException("Model not found: $modelId")
    if (expectedRevision != null && current.revision != expectedRevision) {
      throw RevisionConflictException(current.id, expectedRevision, current.revision)
    }
    val updated = current.copy(
      name = newName?.trim()?.ifEmpty { current.name } ?: current.name,
      description = description ?: current.description,
      selectedBackend = selectedBackend?.wireName ?: current.selectedBackend,
      inputSchemasJson = inputSchemasJson ?: current.inputSchemasJson,
      lastModifiedBy = source.wireName,
      revision = current.revision + 1L,
    )
    modelDao.upsert(updated)
    eventBus.emit(
      type = EventType.CONFIGURATION_UPDATED,
      source = source,
      summary = "Model '${updated.name}' config updated (backend=${updated.selectedBackend})",
      projectId = updated.projectId,
      resourceId = updated.id,
      revision = updated.revision,
      payload = mapOf("backend" to updated.selectedBackend, "source" to source.wireName),
    )
    updated
  }

  suspend fun updateModelSchema(
    modelId: String,
    category: ModelCategory,
    inputSchemas: List<ModelInputFieldSchema>,
    outputSchemas: List<ModelOutputFieldSchema>,
    schemaSource: String = "configured",
    source: EventSource = EventSource.UI,
  ): ModelEntity = mutex.withLock {
    val current = getModel(modelId) ?: throw IllegalArgumentException("Model not found: $modelId")
    val metaObj = runCatching { JSONObject(current.exportMetadataJson) }.getOrDefault(JSONObject())
    metaObj.put("schemaSource", schemaSource)
    metaObj.put("category", category.wireName)
    metaObj.put("schemaNote", "Configured ${category.label} schema (${inputSchemas.size} input(s), ${outputSchemas.size} output(s))")
    val updated = current.copy(
      exportMetadataJson = metaObj.toString(),
      inputSchemasJson = ModelSchemaCodec.encodeInputSchemas(inputSchemas),
      outputSchemasJson = ModelSchemaCodec.encodeOutputSchemas(outputSchemas),
      lastModifiedBy = source.wireName,
      revision = current.revision + 1L,
    )
    modelDao.upsert(updated)
    eventBus.emit(
      type = EventType.CONFIGURATION_UPDATED,
      source = source,
      summary = "Configured ${category.label} schema for '${updated.name}'",
      projectId = updated.projectId,
      resourceId = updated.id,
      revision = updated.revision,
    )
    updated
  }

  suspend fun duplicateModelMetadata(modelId: String, source: EventSource = EventSource.UI): ModelEntity = mutex.withLock {
    val current = getModel(modelId) ?: throw IllegalArgumentException("Model not found: $modelId")
    val copyId = IdGenerator.newId("mdl")
    val duplicated = current.copy(
      id = copyId,
      name = "${current.name} (Copy)",
      loadStatus = ModelLoadStatus.UNLOADED.name,
      importedAtMs = System.currentTimeMillis(),
      lastModifiedBy = source.wireName,
      revision = 1L,
    )
    modelDao.upsert(duplicated)
    eventBus.emit(
      type = EventType.MODEL_IMPORTED,
      source = source,
      summary = "Duplicated metadata for '${current.name}'",
      projectId = duplicated.projectId,
      resourceId = copyId,
      revision = 1L,
    )
    duplicated
  }

  suspend fun removeModel(modelId: String, source: EventSource = EventSource.UI): Boolean = mutex.withLock {
    val current = getModel(modelId) ?: return@withLock false
    runtimeEngine.unloadModel(current.id)
    val othersUsingArtifact = modelDao.getAll().count { it.id != current.id && it.artifactPath == current.artifactPath }
    if (othersUsingArtifact == 0) {
      runCatching { File(current.artifactPath).delete() }
    }
    modelDao.deleteById(current.id)
    eventBus.emit(
      type = EventType.MODEL_REMOVED,
      source = source,
      summary = "Removed model '${current.name}'",
      projectId = current.projectId,
      resourceId = current.id,
    )
    true
  }

  fun compareModels(modelA: ModelEntity, modelB: ModelEntity): JSONObject {
    return JSONObject().apply {
      put("model_a", JSONObject().put("id", modelA.id).put("name", modelA.name).put("size_bytes", modelA.fileSizeBytes).put("format", modelA.format).put("backend", modelA.selectedBackend))
      put("model_b", JSONObject().put("id", modelB.id).put("name", modelB.name).put("size_bytes", modelB.fileSizeBytes).put("format", modelB.format).put("backend", modelB.selectedBackend))
      put("size_diff_bytes", modelA.fileSizeBytes - modelB.fileSizeBytes)
      put("same_sha256", modelA.sha256 == modelB.sha256)
    }
  }
}
