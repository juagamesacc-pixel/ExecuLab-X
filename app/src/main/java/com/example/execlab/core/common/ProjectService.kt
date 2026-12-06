package com.example.execlab.core.common

import com.example.execlab.core.database.ProjectDao
import com.example.execlab.core.database.ProjectEntity
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.filesystem.FilesystemService
import com.example.execlab.data.repositories.AppStateRepository
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File

class ProjectService(
  private val projectDao: ProjectDao,
  private val filesystemService: FilesystemService,
  private val stateRepository: AppStateRepository,
  private val eventBus: ApplicationEventBus,
) {
  private val mutex = Mutex()

  suspend fun ensureDefaultProject(): ProjectEntity {
    val existing = projectDao.getAll()
    if (existing.isNotEmpty()) {
      val currentActive = stateRepository.activeProjectId.value
      val target = existing.firstOrNull { it.id == currentActive } ?: existing.first()
      stateRepository.setActiveProjectId(target.id)
      filesystemService.syncProjectIndex(target.id, EventSource.SYSTEM, emitEvents = false)
      return target
    }
    return createProject(
      name = "Default AI Lab",
      description = "Starter ExecuLab X workspace with NumPy diagnostics, tensor workflow, and Burn/XNNPACK compute examples.",
      source = EventSource.SYSTEM,
      seedTemplates = true,
    )
  }

  suspend fun listProjects(): List<ProjectEntity> = projectDao.getAll()

  suspend fun getProject(projectId: String): ProjectEntity? = projectDao.getById(projectId)

  suspend fun selectProject(projectId: String) {
    val project = projectDao.getById(projectId)
      ?: throw IllegalArgumentException("Project not found: $projectId")
    stateRepository.setActiveProjectId(project.id)
    filesystemService.syncProjectIndex(project.id, EventSource.SYSTEM, emitEvents = false)
  }

  suspend fun createProject(
    name: String,
    description: String = "",
    backend: BackendType = BackendType.AUTO,
    source: EventSource = EventSource.UI,
    seedTemplates: Boolean = true,
  ): ProjectEntity = mutex.withLock {
    val trimmed = name.trim().ifEmpty { "Untitled Lab" }
    val id = IdGenerator.newId("proj")
    val now = System.currentTimeMillis()
    val entity = ProjectEntity(
      id = id,
      name = trimmed,
      description = description,
      rootRelativePath = id,
      activeBackend = backend.wireName,
      createdAtMs = now,
      updatedAtMs = now,
      revision = 1L,
    )
    projectDao.upsert(entity)
    filesystemService.projectDir(id)
    if (seedTemplates) {
      seedStarterFiles(id, source)
    }
    stateRepository.setActiveProjectId(id)
    eventBus.emit(
      type = EventType.PROJECT_CREATED,
      source = source,
      summary = "Created project '$trimmed'",
      projectId = id,
      resourceId = id,
      revision = entity.revision,
      payload = mapOf("name" to trimmed),
    )
    entity
  }

  suspend fun updateProject(
    projectId: String,
    name: String? = null,
    description: String? = null,
    activeBackend: String? = null,
    expectedRevision: Long? = null,
    source: EventSource = EventSource.UI,
  ): ProjectEntity = mutex.withLock {
    val current = projectDao.getById(projectId)
      ?: throw IllegalArgumentException("Project not found: $projectId")
    if (expectedRevision != null && current.revision != expectedRevision) {
      throw RevisionConflictException(projectId, expectedRevision, current.revision)
    }
    val updated = current.copy(
      name = name?.trim()?.ifEmpty { current.name } ?: current.name,
      description = description ?: current.description,
      activeBackend = activeBackend ?: current.activeBackend,
      updatedAtMs = System.currentTimeMillis(),
      revision = current.revision + 1L,
    )
    projectDao.upsert(updated)
    eventBus.emit(
      type = EventType.PROJECT_UPDATED,
      source = source,
      summary = "Updated project '${updated.name}'",
      projectId = updated.id,
      resourceId = updated.id,
      revision = updated.revision,
    )
    updated
  }

  suspend fun renameProject(projectId: String, newName: String, source: EventSource = EventSource.UI): ProjectEntity =
    updateProject(projectId = projectId, name = newName, source = source)

  suspend fun duplicateProject(
    projectId: String,
    newName: String? = null,
    source: EventSource = EventSource.UI,
  ): ProjectEntity = mutex.withLock {
    val existing = projectDao.getById(projectId)
      ?: throw IllegalArgumentException("Project not found: $projectId")
    val cloneName = newName?.trim()?.ifEmpty { null } ?: "${existing.name} (Copy)"
    val id = IdGenerator.newId("proj")
    val now = System.currentTimeMillis()
    val entity = ProjectEntity(
      id = id,
      name = cloneName,
      description = existing.description,
      rootRelativePath = id,
      activeBackend = existing.activeBackend,
      createdAtMs = now,
      updatedAtMs = now,
      revision = 1L,
    )
    projectDao.upsert(entity)
    val srcDir = filesystemService.projectDir(projectId)
    val dstDir = filesystemService.projectDir(id)
    if (srcDir.exists()) {
      srcDir.copyRecursively(dstDir, overwrite = true)
    }
    filesystemService.syncProjectIndex(id, source, emitEvents = false)
    stateRepository.setActiveProjectId(id)
    eventBus.emit(
      type = EventType.PROJECT_CREATED,
      source = source,
      summary = "Duplicated project '${existing.name}' -> '$cloneName'",
      projectId = id,
      resourceId = id,
      revision = entity.revision,
      payload = mapOf("sourceProjectId" to projectId, "name" to cloneName),
    )
    entity
  }

  suspend fun deleteProject(projectId: String, source: EventSource = EventSource.UI): Boolean = mutex.withLock {
    val existing = projectDao.getById(projectId) ?: return@withLock false
    filesystemService.projectDir(projectId).deleteRecursively()
    projectDao.deleteById(projectId)
    val remaining = projectDao.getAll()
    if (stateRepository.activeProjectId.value == projectId) {
      stateRepository.setActiveProjectId(remaining.firstOrNull()?.id)
    }
    eventBus.emit(
      type = EventType.PROJECT_DELETED,
      source = source,
      summary = "Deleted project '${existing.name}'",
      projectId = projectId,
      resourceId = projectId,
    )
    true
  }

  suspend fun exportProject(projectId: String): File {
    val project = projectDao.getById(projectId)
      ?: throw IllegalArgumentException("Project not found: $projectId")
    val safeName = project.name.lowercase().replace(Regex("[^a-z0-9]+"), "_").trim('_').ifEmpty { projectId }
    val outFile = File(filesystemService.tempRoot, "${safeName}_bundle.zip")
    return filesystemService.exportProjectBundle(projectId, outFile)
  }

  suspend fun importProject(zipFile: File, name: String, source: EventSource = EventSource.UI): ProjectEntity {
    val created = createProject(name = name, description = "Imported project bundle", source = source, seedTemplates = false)
    filesystemService.importProjectBundle(created.id, zipFile, source)
    return created
  }

  private suspend fun seedStarterFiles(projectId: String, source: EventSource) {
    filesystemService.createDirectory(projectId, "scripts", source)
    filesystemService.createDirectory(projectId, "data", source)
    filesystemService.createDirectory(projectId, "outputs", source)

    filesystemService.writeFile(
      projectId = projectId,
      relativePath = "scripts/numpy_diagnostic.py",
      content = """
import sys
import platform
import numpy as np

print("Python:", sys.version)
print("Platform:", platform.platform())
print("NumPy:", np.__version__)

x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
print("Shape:", x.shape)
print("Dtype:", x.dtype)
mm = x @ x
print("Matrix multiplication:\n", mm)

np.save("data/diag_matrix.npy", mm)
loaded = np.load("data/diag_matrix.npy")
print("Reloaded exact match:", bool(np.allclose(mm, loaded)))
""".trimIndent(),
      source = source,
    )

    filesystemService.writeFile(
      projectId = projectId,
      relativePath = "scripts/execlab_pipeline.py",
      content = """
import numpy as np
import execlab

print("App status:", execlab.app.status())
print("Hardware:", execlab.hardware.inspect()["cpu_abi"])

# Generate synthetic dataset & tensor
features = np.random.randn(4, 8).astype(np.float32)
tensor_info = execlab.tensors.save_array("sample_features", features)
print("Saved tensor:", tensor_info["id"], tensor_info["shape"])

# Inspect registered models
models = execlab.models.list()
print("Registered models:", len(models))
if models:
    m = execlab.models.load(models[0]["id"])
    res = m.run(inputs={"input_0": features[:1]}, backend="auto")
    print("Inference summary:", res.summary())
    execlab.experiments.save(name="python_pipeline_run", result=res)
""".trimIndent(),
      source = source,
    )

    filesystemService.writeFile(
      projectId = projectId,
      relativePath = "README.md",
      content = """
# ExecuLab X Workspace

This workspace is synchronized live across:
- Jetpack Compose UI
- Chaquopy Embedded Python (with NumPy & `execlab` SDK)
- Rust Burn (Vulkan GPU / Flex CPU) & XNNPACK Compute Runtime
- Live MCP Control Plane + Cloudflare Quick Tunnel
""".trimIndent(),
      source = source,
    )
  }
}
