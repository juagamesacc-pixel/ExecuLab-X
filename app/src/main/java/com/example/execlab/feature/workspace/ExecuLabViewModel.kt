package com.example.execlab.feature.workspace

import android.app.Application
import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.execlab.app.ApplicationServiceRegistry
import com.example.execlab.app.ExecuLabApplication
import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.ModelFormat
import com.example.execlab.core.common.TensorDtype
import com.example.execlab.core.database.BenchmarkEntity
import com.example.execlab.core.database.DatasetEntity
import com.example.execlab.core.database.ExperimentEntity
import com.example.execlab.core.database.FileEntryEntity
import com.example.execlab.core.database.ModelEntity
import com.example.execlab.core.database.ProjectEntity
import com.example.execlab.core.database.PythonSessionEntity
import com.example.execlab.core.database.TensorEntity
import com.example.execlab.core.database.TrainingCheckpointEntity
import com.example.execlab.core.database.TrainingJobEntity
import com.example.execlab.core.database.TrainingModelEntity
import com.example.execlab.core.database.WorkflowEntity
import com.example.execlab.core.events.AppEvent
import com.example.execlab.core.events.SyncBadgeState
import com.example.execlab.core.filesystem.SearchMatch
import com.example.execlab.core.filesystem.StorageBreakdown
import com.example.execlab.core.permissions.PendingApprovalRequest
import com.example.execlab.core.permissions.SecurityPolicy
import com.example.execlab.data.repositories.McpServerRuntimeState
import com.example.execlab.data.repositories.RuntimeStatusSnapshot
import com.example.execlab.executorch.hardware.HardwareProfile
import com.example.execlab.feature.datasets.DatasetPreview
import com.example.execlab.model.inference.InferenceRunResult
import com.example.execlab.model.registry.InputPreprocessor
import com.example.execlab.model.registry.ModelCategory
import com.example.execlab.model.registry.ModelInputFieldSchema
import com.example.execlab.model.registry.ModelOutputFieldSchema
import com.example.execlab.model.tensor.NpyCodec
import com.example.execlab.model.tensor.TensorDiffResult
import com.example.execlab.multimodal.MultimodalFeatureExtractor
import com.example.execlab.python.packages.CuratedPythonPackage
import com.example.execlab.python.runtime.InstalledPackageInfo
import com.example.execlab.python.runtime.PythonExecutionMode
import com.example.execlab.python.runtime.PythonExecutionRequest
import com.example.execlab.python.runtime.PythonExecutionResult
import com.example.execlab.runtime.BurnNativeBridge
import com.example.execlab.runtime.RuntimeInputSpec
import com.example.execlab.training.ExportInputSpec
import com.example.execlab.training.ExportModelResult
import com.example.execlab.training.SplitConfig
import com.example.execlab.training.TrainingEvaluationResult
import com.example.execlab.training.TrainingHyperparams
import com.example.execlab.training.TrainingLayerSpec
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream

class ExecuLabViewModel(application: Application) : AndroidViewModel(application) {
  val registry: ApplicationServiceRegistry = (application as ExecuLabApplication).services

  val activeProjectId: StateFlow<String?> = registry.stateRepository.activeProjectId
  val projects: StateFlow<List<ProjectEntity>> = registry.stateRepository.projects
  val activeFiles: StateFlow<List<FileEntryEntity>> = registry.stateRepository.activeProjectFiles
  val models: StateFlow<List<ModelEntity>> = registry.stateRepository.models
  val tensors: StateFlow<List<TensorEntity>> = registry.stateRepository.tensors
  val datasets: StateFlow<List<DatasetEntity>> = registry.stateRepository.datasets
  val experiments: StateFlow<List<ExperimentEntity>> = registry.stateRepository.experiments
  val benchmarks: StateFlow<List<BenchmarkEntity>> = registry.stateRepository.benchmarks
  val jobs = registry.stateRepository.jobs
  val pythonSessions: StateFlow<List<PythonSessionEntity>> = registry.stateRepository.pythonSessions
  val workflows: StateFlow<List<WorkflowEntity>> = registry.stateRepository.workflows
  val liveEvents: StateFlow<List<AppEvent>> = registry.stateRepository.liveEvents
  val externalSyncBadge: StateFlow<SyncBadgeState?> = registry.stateRepository.externalSyncBadge
  val runtimeStatus: StateFlow<RuntimeStatusSnapshot> = registry.stateRepository.runtimeStatus
  val vulkanEnabled: StateFlow<Boolean> = registry.runtimePreferences.vulkanEnabled
  val mcpServerState: StateFlow<McpServerRuntimeState> = registry.stateRepository.mcpServerState
  val mcpLogs = registry.stateRepository.mcpRequestLogs
  val securityPolicy: StateFlow<SecurityPolicy> = registry.securityService.policy
  val pendingApprovals: StateFlow<List<PendingApprovalRequest>> = registry.securityService.pendingApprovals
  val hardwareProfile: StateFlow<HardwareProfile?> = registry.hardwareService.hardwareProfile

  val pythonHistory: StateFlow<List<PythonExecutionResult>> = registry.pythonEngine.executionHistory
  val installedPackages: StateFlow<List<InstalledPackageInfo>> = registry.pythonEngine.installedPackages
  val lastPythonConsole: StateFlow<String> = registry.pythonEngine.lastConsoleText
  val lastPythonCharts = registry.pythonEngine.lastCharts
  val lastInferenceResult: StateFlow<InferenceRunResult?> = registry.inferenceService.lastResult
  val inferenceHistory: StateFlow<List<InferenceRunResult>> = registry.inferenceService.inferenceHistory

  val trainingModels: StateFlow<List<TrainingModelEntity>> = registry.stateRepository.trainingModels
  val trainingJobs: StateFlow<List<TrainingJobEntity>> = registry.stateRepository.trainingJobs
  val trainingCheckpoints: StateFlow<List<TrainingCheckpointEntity>> = registry.stateRepository.trainingCheckpoints

  private val _lastTrainingEval = MutableStateFlow<TrainingEvaluationResult?>(null)
  val lastTrainingEval: StateFlow<TrainingEvaluationResult?> = _lastTrainingEval.asStateFlow()

  private val _lastExportResult = MutableStateFlow<ExportModelResult?>(null)
  val lastExportResult: StateFlow<ExportModelResult?> = _lastExportResult.asStateFlow()

  private val _isExportingModel = MutableStateFlow(false)
  val isExportingModel: StateFlow<Boolean> = _isExportingModel.asStateFlow()

  private val _selectedFilePath = MutableStateFlow<String?>("scripts/numpy_diagnostic.py")
  val selectedFilePath: StateFlow<String?> = _selectedFilePath.asStateFlow()

  private val _editorText = MutableStateFlow("")
  val editorText: StateFlow<String> = _editorText.asStateFlow()

  private val _editorDirty = MutableStateFlow(false)
  val editorDirty: StateFlow<Boolean> = _editorDirty.asStateFlow()

  private val _searchMatches = MutableStateFlow<List<SearchMatch>>(emptyList())
  val searchMatches: StateFlow<List<SearchMatch>> = _searchMatches.asStateFlow()

  private val _datasetPreview = MutableStateFlow<DatasetPreview?>(null)
  val datasetPreview: StateFlow<DatasetPreview?> = _datasetPreview.asStateFlow()

  private val _statusMessage = MutableStateFlow<String?>(null)
  val statusMessage: StateFlow<String?> = _statusMessage.asStateFlow()

  private val _mcpToolOutput = MutableStateFlow("")
  val mcpToolOutput: StateFlow<String> = _mcpToolOutput.asStateFlow()

  private val _storageBreakdown = MutableStateFlow<StorageBreakdown?>(null)
  val storageBreakdown: StateFlow<StorageBreakdown?> = _storageBreakdown.asStateFlow()

  private val _tensorSlicePreview = MutableStateFlow<List<Double>>(emptyList())
  val tensorSlicePreview: StateFlow<List<Double>> = _tensorSlicePreview.asStateFlow()

  private val _tensorDiffResult = MutableStateFlow<TensorDiffResult?>(null)
  val tensorDiffResult: StateFlow<TensorDiffResult?> = _tensorDiffResult.asStateFlow()

  private val _isPythonRunning = MutableStateFlow(false)
  val isPythonRunning: StateFlow<Boolean> = _isPythonRunning.asStateFlow()

  private val _activePythonExecId = MutableStateFlow<String?>(null)
  val activePythonExecId: StateFlow<String?> = _activePythonExecId.asStateFlow()

  private val _recentFiles = MutableStateFlow<List<String>>(emptyList())
  val recentFiles: StateFlow<List<String>> = _recentFiles.asStateFlow()

  private val _activeOperation = MutableStateFlow<String?>(null)
  val activeOperation: StateFlow<String?> = _activeOperation.asStateFlow()

  private val _lastError = MutableStateFlow<String?>(null)
  val lastError: StateFlow<String?> = _lastError.asStateFlow()

  private val _selectedInferenceModelId = MutableStateFlow<String?>(null)
  val selectedInferenceModelId: StateFlow<String?> = _selectedInferenceModelId.asStateFlow()

  private val _isInferenceRunning = MutableStateFlow(false)
  val isInferenceRunning: StateFlow<Boolean> = _isInferenceRunning.asStateFlow()

  init {
    // Keep editor synced when an external source (MCP or Python) modifies the currently open file
    viewModelScope.launch {
      registry.eventBus.events.collect { ev ->
        val currentPath = _selectedFilePath.value
        val pid = activeProjectId.value
        if (currentPath != null && pid != null && ev.projectId == pid && ev.source != EventSource.UI) {
          val modifiedPath = ev.payload["path"] ?: ev.payload["to"]
          if (modifiedPath == currentPath || ev.payload["changedPaths"]?.contains(currentPath) == true) {
            if (!_editorDirty.value) {
              runCatching { registry.filesystemService.readFile(pid, currentPath) }
                .onSuccess { _editorText.value = it }
            }
          }
        }
      }
    }
    refreshStorageBreakdown()
  }

  fun clearStatusMessage() {
    _statusMessage.value = null
  }

  fun clearError() {
    _lastError.value = null
  }

  fun dismissSyncBadge() {
    registry.eventBus.clearSyncBadge()
  }

  fun selectProject(projectId: String) = viewModelScope.launch {
    runCatching {
      registry.projectService.selectProject(projectId)
      _selectedFilePath.value = null
      _editorText.value = ""
      _editorDirty.value = false
      _recentFiles.value = emptyList()
      refreshStorageBreakdown()
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun createProject(name: String, description: String) = viewModelScope.launch {
    runCatching {
      val p = registry.projectService.createProject(name, description, source = EventSource.UI)
      _statusMessage.value = "Created project '${p.name}'"
      refreshStorageBreakdown()
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun renameProject(projectId: String, newName: String) = viewModelScope.launch {
    runCatching {
      val p = registry.projectService.renameProject(projectId, newName, EventSource.UI)
      _statusMessage.value = "Renamed project to '${p.name}'"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun updateProjectConfig(
    projectId: String,
    name: String,
    description: String,
    activeBackend: BackendType,
  ) = viewModelScope.launch {
    runCatching {
      val p = registry.projectService.updateProject(
        projectId = projectId,
        name = name,
        description = description,
        activeBackend = activeBackend.wireName,
        source = EventSource.UI,
      )
      _statusMessage.value = "Updated project '${p.name}'"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun duplicateProject(projectId: String, newName: String? = null) = viewModelScope.launch {
    _activeOperation.value = "Duplicating project..."
    try {
      val p = registry.projectService.duplicateProject(projectId, newName, EventSource.UI)
      _selectedFilePath.value = null
      _editorText.value = ""
      _editorDirty.value = false
      _recentFiles.value = emptyList()
      _statusMessage.value = "Duplicated project -> '${p.name}'"
      refreshStorageBreakdown()
    } catch (t: Throwable) {
      _lastError.value = t.message
      _statusMessage.value = t.message
    } finally {
      _activeOperation.value = null
    }
  }

  fun deleteProject(projectId: String) = viewModelScope.launch {
    runCatching {
      registry.projectService.deleteProject(projectId, EventSource.UI)
      _selectedFilePath.value = null
      _editorText.value = ""
      _editorDirty.value = false
      _recentFiles.value = emptyList()
      refreshStorageBreakdown()
      _statusMessage.value = "Deleted project"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun openFile(relativePath: String) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      val content = registry.filesystemService.readFile(pid, relativePath)
      _selectedFilePath.value = relativePath
      _editorText.value = content
      _editorDirty.value = false
      _recentFiles.value = (listOf(relativePath) + _recentFiles.value.filter { it != relativePath }).take(8)
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun updateEditorText(newText: String) {
    _editorText.value = newText
    _editorDirty.value = true
  }

  fun saveActiveFile() = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    val path = _selectedFilePath.value ?: return@launch
    runCatching {
      registry.filesystemService.writeFile(pid, path, _editorText.value, EventSource.UI)
      _editorDirty.value = false
      _statusMessage.value = "Saved $path"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun createWorkspaceFile(relativePath: String, content: String = "") = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      registry.filesystemService.createFile(pid, relativePath, content, EventSource.UI)
      openFile(relativePath)
    }.onFailure { _statusMessage.value = it.message }
  }

  fun createWorkspaceDir(relativePath: String) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      registry.filesystemService.createDirectory(pid, relativePath, EventSource.UI)
    }.onFailure { _statusMessage.value = it.message }
  }

  fun renameWorkspacePath(fromPath: String, toPath: String, isRename: Boolean = true) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      val updated = if (isRename) {
        registry.filesystemService.renamePath(pid, fromPath, toPath, EventSource.UI)
      } else {
        registry.filesystemService.movePath(pid, fromPath, toPath, EventSource.UI)
      }
      if (_selectedFilePath.value == fromPath) {
        _selectedFilePath.value = updated.relativePath
      }
      _recentFiles.value = _recentFiles.value.map { if (it == fromPath) updated.relativePath else it }
      _statusMessage.value = "${if (isRename) "Renamed" else "Moved"} $fromPath -> ${updated.relativePath}"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun importFileIntoWorkspace(uri: Uri, targetDirectory: String = "data") = viewModelScope.launch(Dispatchers.IO) {
    val pid = activeProjectId.value ?: return@launch
    _activeOperation.value = "Importing file into workspace..."
    try {
      val copied = copyUriToTempFile(getApplication(), uri, registry.filesystemService.tempRoot)
      val cleanDir = targetDirectory.trim().trim('/')
      val rel = if (cleanDir.isEmpty()) copied.name else "$cleanDir/${copied.name}"
      val entry = registry.filesystemService.writeBytes(pid, rel, copied.readBytes(), EventSource.UI)
      refreshStorageBreakdown()
      _statusMessage.value = "Imported ${entry.relativePath} (${entry.sizeBytes} bytes)"
    } catch (t: Throwable) {
      _lastError.value = t.message
      _statusMessage.value = "Import failed: ${t.message}"
    } finally {
      _activeOperation.value = null
    }
  }

  fun exportWorkspaceFileToUri(uri: Uri, relativePath: String) = viewModelScope.launch(Dispatchers.IO) {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      val bytes = registry.filesystemService.readBytes(pid, relativePath)
      getApplication<Application>().contentResolver.openOutputStream(uri)?.use { out ->
        out.write(bytes)
        out.flush()
      } ?: throw IllegalStateException("Unable to open destination URI")
      _statusMessage.value = "Exported $relativePath (${bytes.size} bytes)"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = "Export failed: ${it.message}"
    }
  }

  fun importProjectBundleFromUri(uri: Uri, projectName: String) = viewModelScope.launch(Dispatchers.IO) {
    _activeOperation.value = "Importing project ZIP bundle..."
    try {
      val zip = copyUriToTempFile(getApplication(), uri, registry.filesystemService.tempRoot)
      val imported = registry.projectService.importProject(zip, projectName.ifBlank { zip.nameWithoutExtension }, EventSource.UI)
      refreshStorageBreakdown()
      _statusMessage.value = "Imported project '${imported.name}'"
    } catch (t: Throwable) {
      _lastError.value = t.message
      _statusMessage.value = "Bundle import failed: ${t.message}"
    } finally {
      _activeOperation.value = null
    }
  }

  fun exportProjectBundleToUri(uri: Uri) = viewModelScope.launch(Dispatchers.IO) {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      val zip = registry.projectService.exportProject(pid)
      getApplication<Application>().contentResolver.openOutputStream(uri)?.use { out ->
        zip.inputStream().use { it.copyTo(out) }
      } ?: throw IllegalStateException("Unable to open destination URI")
      _statusMessage.value = "Exported project bundle (${zip.length()} bytes)"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = "Bundle export failed: ${it.message}"
    }
  }

  fun deleteWorkspacePath(relativePath: String) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      registry.filesystemService.deletePath(pid, relativePath, EventSource.UI)
      if (_selectedFilePath.value == relativePath) {
        _selectedFilePath.value = null
        _editorText.value = ""
      }
      _recentFiles.value = _recentFiles.value.filter { it != relativePath }
      refreshStorageBreakdown()
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun searchWorkspace(query: String) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    _searchMatches.value = registry.filesystemService.searchWorkspace(pid, query)
  }

  fun runPythonCode(
    code: String,
    sessionId: String? = null,
    allowNetwork: Boolean = false,
  ) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    _isPythonRunning.value = true
    val req = PythonExecutionRequest(
      projectId = pid,
      code = code,
      sessionId = sessionId?.takeIf { it.isNotBlank() },
      allowNetwork = allowNetwork,
      mode = PythonExecutionMode.CODE,
      source = EventSource.UI,
    )
    _activePythonExecId.value = req.executionId
    try {
      val res = registry.pythonEngine.execute(req)
      if (res.exitCode != 0) {
        _statusMessage.value = "Python exited with code ${res.exitCode}"
      }
    } catch (t: Throwable) {
      _statusMessage.value = "Python error: ${t.message}"
    } finally {
      _isPythonRunning.value = false
      _activePythonExecId.value = null
    }
  }

  fun runActiveEditorScript(sessionId: String? = null) {
    viewModelScope.launch {
      val pid = activeProjectId.value ?: return@launch
      val path = _selectedFilePath.value
      if (path != null && _editorDirty.value) {
        registry.filesystemService.writeFile(pid, path, _editorText.value, EventSource.UI)
        _editorDirty.value = false
      }
      runPythonCode(_editorText.value, sessionId = sessionId)
    }
  }

  fun cancelActivePython() = viewModelScope.launch {
    val eid = _activePythonExecId.value ?: return@launch
    registry.pythonEngine.cancel(eid)
  }

  fun runNumpyDiagnostic() = viewModelScope.launch {
    val diag = registry.pythonEngine.runStartupDiagnostics()
    val pid = activeProjectId.value
    if (pid != null && registry.filesystemService.getMetadata(pid, "scripts/numpy_diagnostic.py") != null) {
      val code = registry.filesystemService.readFile(pid, "scripts/numpy_diagnostic.py")
      runPythonCode(code)
    } else {
      _statusMessage.value = "NumPy=${diag.optString("numpy_version")}"
    }
  }

  fun testPythonPackage(packageName: String) = viewModelScope.launch {
    runCatching {
      val res = registry.pythonEngine.testPackageImport(packageName)
      _statusMessage.value = if (res.optBoolean("ok")) {
        "Import '$packageName' OK (v${res.optString("version")})"
      } else {
        "Import '$packageName' failed: ${res.optString("error")}"
      }
    }.onFailure { _statusMessage.value = it.message }
  }

  fun resetPythonSession(sessionId: String) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    registry.pythonEngine.resetSession(pid, sessionId, EventSource.UI)
  }

  fun getCuratedPackages(): List<CuratedPythonPackage> = registry.pythonEngine.getCuratedCatalog()

  fun importModelFromUri(uri: Uri) = viewModelScope.launch(Dispatchers.IO) {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      val copied = copyUriToTempFile(getApplication(), uri, registry.filesystemService.tempRoot)
      val m = registry.modelService.importModel(pid, copied, source = EventSource.UI)
      _statusMessage.value = "Imported '${m.name}' (${m.validationStatus})"
    }.onFailure { _statusMessage.value = "Model import failed: ${it.message}" }
  }

  fun importWorkspaceArtifactAsModel(relativePath: String) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      val file = registry.filesystemService.resolveSafePath(pid, relativePath)
      val m = registry.modelService.importModel(pid, file, source = EventSource.UI)
      _statusMessage.value = "Registered '${m.name}'"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun validateModel(modelId: String) = viewModelScope.launch {
    runCatching { registry.modelService.validateModel(modelId, EventSource.UI) }
      .onFailure { _statusMessage.value = it.message }
  }

  fun loadModel(modelId: String) = viewModelScope.launch {
    runCatching { registry.modelService.loadModel(modelId, EventSource.UI) }
      .onFailure { _statusMessage.value = it.message }
  }

  fun unloadModel(modelId: String) = viewModelScope.launch {
    runCatching { registry.modelService.unloadModel(modelId, EventSource.UI) }
      .onFailure { _statusMessage.value = it.message }
  }

  fun updateModelBackend(modelId: String, backend: BackendType) = viewModelScope.launch {
    runCatching {
      registry.modelService.updateModelConfiguration(modelId, selectedBackend = backend, source = EventSource.UI)
    }.onFailure { _statusMessage.value = it.message }
  }

  fun renameModel(modelId: String, newName: String) = viewModelScope.launch {
    runCatching {
      registry.modelService.updateModelConfiguration(modelId, newName = newName, source = EventSource.UI)
    }.onFailure { _statusMessage.value = it.message }
  }

  fun duplicateModelMetadata(modelId: String) = viewModelScope.launch {
    runCatching { registry.modelService.duplicateModelMetadata(modelId, EventSource.UI) }
      .onFailure { _statusMessage.value = it.message }
  }

  fun removeModel(modelId: String) = viewModelScope.launch {
    runCatching { registry.modelService.removeModel(modelId, EventSource.UI) }
      .onFailure { _statusMessage.value = it.message }
  }

  fun selectModelForInference(modelId: String) {
    _selectedInferenceModelId.value = modelId
  }

  fun updateModelSchema(
    modelId: String,
    category: ModelCategory,
    inputs: List<ModelInputFieldSchema>,
    outputs: List<ModelOutputFieldSchema>,
  ) = viewModelScope.launch {
    runCatching {
      val updated = registry.modelService.updateModelSchema(modelId, category, inputs, outputs, "configured", EventSource.UI)
      _statusMessage.value = "Updated ${category.label} schema for '${updated.name}'"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun createTensor(
    name: String,
    shape: List<Long>,
    dtype: TensorDtype,
    mode: String,
    seed: Long? = null,
    customValues: DoubleArray? = null,
  ) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      val t = if (customValues != null) {
        registry.tensorService.createTensorFromDoubles(pid, name, shape, dtype, customValues, EventSource.UI)
      } else {
        registry.tensorService.createInitializedTensor(pid, name, shape, dtype, mode, seed = seed, source = EventSource.UI)
      }
      _statusMessage.value = "Created tensor '${t.name}' ${t.shapeJson}"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun transformTensor(tensorId: String, op: String) = viewModelScope.launch {
    runCatching {
      val t = registry.tensorService.transformTensor(tensorId, op, source = EventSource.UI)
      _statusMessage.value = "Transformed -> '${t.name}'"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun loadTensorSlice(tensorId: String, offset: Int = 0) = viewModelScope.launch {
    runCatching {
      _tensorSlicePreview.value = registry.tensorService.readTensorSlice(tensorId, offset, 48)
    }.onFailure { _statusMessage.value = it.message }
  }

  fun compareTensors(aId: String, bId: String) = viewModelScope.launch {
    runCatching {
      _tensorDiffResult.value = registry.tensorService.compareTensors(aId, bId)
    }.onFailure { _statusMessage.value = it.message }
  }

  fun exportTensorToWorkspace(tensorId: String, relativePath: String) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      val p = registry.tensorService.exportNpyToProject(tensorId, pid, relativePath, EventSource.UI)
      _statusMessage.value = "Exported .npy to $p"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun runInference(
    modelId: String,
    methodName: String,
    backend: BackendType,
    tensorIds: List<String>,
  ) = viewModelScope.launch {
    _isInferenceRunning.value = true
    try {
      val specs = tensorIds.mapIndexed { idx, tid ->
        val t = registry.tensorService.getTensor(tid)
          ?: throw IllegalArgumentException("Tensor not found: $tid")
        val decoded = NpyCodec.decode(File(t.dataFilePath).readBytes())
        RuntimeInputSpec(
          name = "input_$idx",
          dtype = decoded.dtype,
          shape = decoded.shape,
          rawLittleEndianBytes = decoded.rawLittleEndianBytes,
        )
      }
      val res = registry.inferenceService.runInference(
        modelIdOrName = modelId,
        methodName = methodName,
        backend = backend,
        inputs = specs,
        warmupRun = false,
        source = EventSource.UI,
      )
      _statusMessage.value = "Ran ${res.modelName} in ${"%.2f".format(res.latencyMs)} ms (${res.actualBackend})"
    } catch (t: Throwable) {
      _lastError.value = "Inference failed: ${t.message}"
      _statusMessage.value = "Inference failed: ${t.message}"
    } finally {
      _isInferenceRunning.value = false
    }
  }

  fun runDynamicInference(
    modelId: String,
    methodName: String,
    backend: BackendType,
    specs: List<RuntimeInputSpec>,
    warmupRun: Boolean = false,
  ) = viewModelScope.launch {
    _isInferenceRunning.value = true
    try {
      val res = registry.inferenceService.runInference(
        modelIdOrName = modelId,
        methodName = methodName,
        backend = backend,
        inputs = specs,
        warmupRun = warmupRun,
        source = EventSource.UI,
      )
      _statusMessage.value = "Ran ${res.modelName} in ${"%.2f".format(res.latencyMs)} ms (${res.actualBackend})"
    } catch (t: Throwable) {
      _lastError.value = "Inference failed: ${t.message}"
      _statusMessage.value = "Inference failed: ${t.message}"
    } finally {
      _isInferenceRunning.value = false
    }
  }

  fun runBatchInferenceFromDataset(
    modelId: String,
    methodName: String,
    backend: BackendType,
    datasetId: String,
    targetSchema: ModelInputFieldSchema,
  ) = viewModelScope.launch(Dispatchers.IO) {
    runCatching {
      val preview = registry.datasetService.previewDataset(datasetId, offset = 0, limit = 32)
      require(preview.rows.isNotEmpty()) { "Selected dataset has no rows for batch inference" }
      val batchSpecs = preview.rows.map { row ->
        val numericText = row.mapNotNull { it.toDoubleOrNull() }.joinToString(",")
          .ifEmpty { row.joinToString(",") }
        val itemShape = listOf(1L, row.count { it.toDoubleOrNull() != null }.coerceAtLeast(1).toLong())
        listOf(InputPreprocessor.buildArraySpec(targetSchema, numericText, itemShape.joinToString(",")))
      }
      val job = registry.inferenceService.runBatchInferenceJob(modelId, methodName, backend, batchSpecs, EventSource.UI)
      _statusMessage.value = "Queued batch inference job ${job.id} (${batchSpecs.size} rows)"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = "Batch inference failed: ${it.message}"
    }
  }

  fun preprocessImageInput(uri: Uri, schema: ModelInputFieldSchema): Pair<RuntimeInputSpec, String>? {
    return runCatching {
      InputPreprocessor.buildImageSpecFromUri(getApplication(), uri, schema)
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = "Image preprocessing failed: ${it.message}"
    }.getOrNull()
  }

  fun extractVideoInputSpec(uri: Uri, schema: ModelInputFieldSchema): Pair<RuntimeInputSpec, String>? {
    return runCatching {
      val dim = (schema.shape.lastOrNull()?.toInt() ?: 16).coerceIn(4, 256)
      val (vec, _, summary) = MultimodalFeatureExtractor.extractVideoFeaturesFromUri(
        context = getApplication(),
        uri = uri,
        featureDim = dim,
      )
      val spec = RuntimeInputSpec(
        name = schema.name,
        dtype = TensorDtype.FLOAT32,
        shape = listOf(1L, dim.toLong()),
        rawLittleEndianBytes = NpyCodec.floatsToBytes(vec),
      )
      spec to "Video ($summary) -> [1, $dim]"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = "Video preprocessing failed: ${it.message}"
    }.getOrNull()
  }

  fun preprocessFileUri(uri: Uri, schema: ModelInputFieldSchema): Pair<RuntimeInputSpec, String>? {
    return runCatching {
      val copied = copyUriToTempFile(getApplication(), uri, registry.filesystemService.tempRoot)
      val spec = InputPreprocessor.buildFileSpec(copied, schema)
      spec to "${copied.name} -> ${spec.shape} ${spec.dtype.wireName}"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = "File preprocessing failed: ${it.message}"
    }.getOrNull()
  }

  fun preprocessWorkspaceFileInput(relativePath: String, schema: ModelInputFieldSchema): RuntimeInputSpec? {
    val pid = activeProjectId.value ?: return null
    return runCatching {
      val f = registry.filesystemService.resolveSafePath(pid, relativePath)
      InputPreprocessor.buildFileSpec(f, schema)
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = "File input error: ${it.message}"
    }.getOrNull()
  }

  fun launchStreamingInference(modelId: String, methodName: String, backend: BackendType, tensorIds: List<String>) =
    viewModelScope.launch {
      runCatching {
        val specs = tensorIds.mapIndexed { idx, tid ->
          val t = registry.tensorService.getTensor(tid)!!
          val decoded = NpyCodec.decode(File(t.dataFilePath).readBytes())
          RuntimeInputSpec("input_$idx", decoded.dtype, decoded.shape, rawLittleEndianBytes = decoded.rawLittleEndianBytes)
        }
        val job = registry.inferenceService.startStreamingInference(modelId, methodName, backend, { specs }, 400L, 12, EventSource.UI)
        _statusMessage.value = "Streaming job ${job.id} started"
      }.onFailure { _statusMessage.value = it.message }
    }

  fun saveLastInferenceAsExperiment(name: String, notes: String = "") = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    val last = lastInferenceResult.value ?: return@launch
    runCatching {
      registry.experimentService.saveFromInference(pid, name, last, notes, EventSource.UI)
      _statusMessage.value = "Saved experiment '$name'"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun runStructuredExperiment(
    name: String,
    modelId: String?,
    datasetId: String?,
    scriptPath: String?,
    inlineCode: String?,
    parametersJson: String,
    backend: BackendType,
    notes: String,
  ) = viewModelScope.launch(Dispatchers.IO) {
    val pid = activeProjectId.value ?: return@launch
    _activeOperation.value = "Running experiment '$name'..."
    val t0 = System.nanoTime()
    val logs = StringBuilder()
    try {
      val cleanParams = parametersJson.trim().ifEmpty { "{}" }
      val metrics = JSONObject()
      var actualBackend = "Python/NumPy"
      var status = "COMPLETED"
      var outSummary = "[]"
      var datasetRows = 0L

      if (!datasetId.isNullOrBlank()) {
        val ds = registry.datasetService.getDataset(datasetId)
        if (ds != null) {
          datasetRows = ds.rowCount
          metrics.put("dataset_rows", ds.rowCount)
          metrics.put("dataset_columns", ds.columnCount)
          logs.appendLine("[Dataset] Linked '${ds.name}' (${ds.rowCount} rows x ${ds.columnCount} cols, ${ds.format})")
        }
      }

      if (!inlineCode.isNullOrBlank() || !scriptPath.isNullOrBlank()) {
        val codeToRun = if (!inlineCode.isNullOrBlank()) {
          inlineCode
        } else {
          registry.filesystemService.readFile(pid, scriptPath!!)
        }
        val headerVars = buildString {
          appendLine("EXPERIMENT_NAME = ${JSONObject.quote(name)}")
          appendLine("EXPERIMENT_DATASET_ID = ${JSONObject.quote(datasetId ?: "")}")
          appendLine("EXPERIMENT_MODEL_ID = ${JSONObject.quote(modelId ?: "")}")
          appendLine("EXPERIMENT_PARAMS = $cleanParams")
        }
        logs.appendLine("[Python] Executing ${scriptPath ?: "inline snippet"}...")
        val pyRes = registry.pythonEngine.execute(
          PythonExecutionRequest(
            projectId = pid,
            code = "$headerVars\n$codeToRun",
            source = EventSource.UI,
          )
        )
        metrics.put("python_exit_code", pyRes.exitCode)
        metrics.put("python_duration_ms", pyRes.durationMs)
        if (pyRes.stdout.isNotBlank()) logs.appendLine(pyRes.stdout.trim())
        if (pyRes.stderr.isNotBlank()) logs.appendLine("[stderr] ${pyRes.stderr.trim()}")
        if (pyRes.exitCode != 0) status = "FAILED"
      }

      if (!modelId.isNullOrBlank() && status == "COMPLETED") {
        val model = registry.modelService.getModel(modelId)
        val runnable = model != null && (
          model.format == ModelFormat.BURN_WEIGHTS.wireName ||
            model.format == ModelFormat.MODEL_BUNDLE.wireName
          )
        if (runnable) {
          val specs = if (!datasetId.isNullOrBlank()) {
            val preview = registry.datasetService.previewDataset(datasetId, offset = 0, limit = 1)
            val row = preview.rows.firstOrNull().orEmpty()
            val floats = row.mapNotNull { it.toFloatOrNull() }.ifEmpty { listOf(0.1f, 0.2f, 0.3f, 0.4f) }
            listOf(
              RuntimeInputSpec(
                name = "input_0",
                dtype = TensorDtype.FLOAT32,
                shape = listOf(1L, floats.size.toLong()),
                rawLittleEndianBytes = NpyCodec.floatsToBytes(floats.toFloatArray()),
              )
            )
          } else {
            listOf(
              RuntimeInputSpec(
                name = "input_0",
                dtype = TensorDtype.FLOAT32,
                shape = listOf(1L, 4L),
                rawLittleEndianBytes = NpyCodec.floatsToBytes(floatArrayOf(0.1f, 0.2f, 0.3f, 0.4f)),
              )
            )
          }
          logs.appendLine("[ComputeRuntime] Running inference on '${model!!.name}' (requested=${backend.wireName})...")
          val inf = registry.inferenceService.runInference(
            modelIdOrName = model.id,
            methodName = "forward",
            backend = backend,
            inputs = specs,
            source = EventSource.UI,
          )
          actualBackend = inf.actualBackend
          metrics.put("inference_latency_ms", inf.latencyMs)
          metrics.put("peak_pss_mb", inf.peakPssMb)
          metrics.put("cpu_fallback", inf.cpuFallback)
          outSummary = JSONArray(
            inf.outputs.map { o ->
              JSONObject()
                .put("index", o.index)
                .put("kind", o.kind)
                .put("tensor_id", o.tensorEntity?.id)
                .put("scalar_value", o.scalarValue)
            }
          ).toString()
          logs.appendLine("[ComputeRuntime] Completed on ${inf.actualBackend} in ${"%.2f".format(inf.latencyMs)} ms")
        } else if (model != null) {
          actualBackend = "Python/Metadata"
          logs.appendLine("[Model] Linked non-executable artifact '${model.name}' (${model.format})")
        }
      }

      val totalMs = (System.nanoTime() - t0) / 1_000_000.0
      metrics.put("total_elapsed_ms", totalMs)
      val rt = runtimeStatus.value
      val runtimeInfo = JSONObject().apply {
        put("python_version", rt.pythonVersion)
        put("numpy_version", rt.numpyVersion)
        put("backend_actual", actualBackend)
        put("dataset_rows", datasetRows)
      }.toString()
      val config = JSONObject().apply {
        put("model_id", modelId ?: JSONObject.NULL)
        put("dataset_id", datasetId ?: JSONObject.NULL)
        put("script_path", scriptPath ?: JSONObject.NULL)
        put("backend_requested", backend.wireName)
      }.toString()

      val exp = registry.experimentService.createExperiment(
        projectId = pid,
        name = name,
        modelId = modelId?.takeIf { it.isNotBlank() },
        methodName = if (!modelId.isNullOrBlank()) "forward" else null,
        backendRequested = backend.wireName,
        backendActual = actualBackend,
        status = status,
        latencyMs = totalMs,
        outputSummaryJson = outSummary,
        metricsJson = metrics.toString(),
        notes = notes,
        source = EventSource.UI,
        datasetId = datasetId?.takeIf { it.isNotBlank() },
        scriptPath = scriptPath?.takeIf { it.isNotBlank() },
        configJson = config,
        parametersJson = cleanParams,
        logsText = logs.toString().trim(),
        runtimeInfoJson = runtimeInfo,
      )
      _statusMessage.value = "Experiment '${exp.name}' $status (${"%.1f".format(totalMs)} ms)"
    } catch (t: Throwable) {
      _lastError.value = "Experiment failed: ${t.message}"
      _statusMessage.value = "Experiment failed: ${t.message}"
    } finally {
      _activeOperation.value = null
    }
  }

  fun replayExperiment(experimentId: String) = viewModelScope.launch(Dispatchers.IO) {
    runCatching {
      val e = registry.experimentService.getExperiment(experimentId)
        ?: throw IllegalArgumentException("Experiment not found")
      val backend = BackendType.entries.firstOrNull { it.wireName == e.backendRequested } ?: BackendType.AUTO
      runStructuredExperiment(
        name = "${e.name}_replay",
        modelId = e.modelId,
        datasetId = e.datasetId,
        scriptPath = e.scriptPath,
        inlineCode = null,
        parametersJson = e.parametersJson,
        backend = backend,
        notes = "Replay of ${e.id}",
      )
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = "Replay failed: ${it.message}"
    }
  }

  fun exportExperimentToWorkspace(experimentId: String) = viewModelScope.launch {
    runCatching {
      val path = registry.experimentService.exportExperiment(
        experimentId,
        "outputs/experiments/$experimentId.json",
        EventSource.UI,
      )
      _statusMessage.value = "Exported experiment to $path"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun deleteExperiment(experimentId: String) = viewModelScope.launch {
    runCatching {
      registry.experimentService.deleteExperiment(experimentId)
      _statusMessage.value = "Deleted experiment"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun importDatasetFromUri(uri: Uri) = viewModelScope.launch(Dispatchers.IO) {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      val copied = copyUriToTempFile(getApplication(), uri, registry.filesystemService.tempRoot)
      val d = registry.datasetService.importDataset(pid, copied, source = EventSource.UI)
      _statusMessage.value = "Imported dataset '${d.name}'"
    }.onFailure { _statusMessage.value = "Dataset import failed: ${it.message}" }
  }

  fun createDataset(
    name: String,
    format: String,
    headers: List<String>,
    rows: List<List<String>>,
  ) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      val d = registry.datasetService.createDatasetFromSpec(pid, name, format, headers, rows, EventSource.UI)
      _datasetPreview.value = registry.datasetService.previewDataset(d.id)
      _statusMessage.value = "Created ${d.format.uppercase()} dataset '${d.name}'"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun generateSampleCsvDataset(name: String, rows: Int = 24) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    val dataRows = List(rows) { i ->
      listOf(i.toString(), "%.4f".format(i * 0.1), "%.4f".format(kotlin.math.sin(i * 0.25)), (i % 3).toString())
    }
    val d = registry.datasetService.createCsvDatasetFromRows(pid, name, listOf("id", "x", "signal", "label"), dataRows, EventSource.UI)
    _datasetPreview.value = registry.datasetService.previewDataset(d.id)
  }

  fun previewDataset(datasetId: String, searchQuery: String = "", offset: Int = 0, limit: Int = 50) = viewModelScope.launch {
    runCatching { _datasetPreview.value = registry.datasetService.previewDataset(datasetId, offset, limit, searchQuery) }
      .onFailure { _statusMessage.value = it.message }
  }

  fun saveEditedDatasetRows(datasetId: String, headers: List<String>, rows: List<List<String>>) = viewModelScope.launch {
    runCatching {
      val updated = registry.datasetService.updateDatasetRows(datasetId, headers, rows, EventSource.UI)
      _datasetPreview.value = registry.datasetService.previewDataset(updated.id)
      _statusMessage.value = "Saved dataset '${updated.name}' (rev ${updated.revision}, ${updated.rowCount} rows)"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun updateDatasetColumnConfig(datasetId: String, featureColumns: List<String>, labelColumn: String?) = viewModelScope.launch {
    runCatching {
      val updated = registry.datasetService.updateColumnConfig(datasetId, featureColumns, labelColumn, EventSource.UI)
      _datasetPreview.value = registry.datasetService.previewDataset(updated.id)
      _statusMessage.value = "Updated columns on '${updated.name}'"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun transformDataset(datasetId: String, op: String, param: Int = 100) = viewModelScope.launch {
    runCatching {
      val d = registry.datasetService.transformDataset(datasetId, op, param, EventSource.UI)
      _statusMessage.value = "Created '${d.name}' (${d.rowCount} rows)"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun splitDataset(datasetId: String) = viewModelScope.launch {
    runCatching {
      val list = registry.datasetService.splitDataset(datasetId, source = EventSource.UI)
      _statusMessage.value = "Created ${list.size} dataset splits"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun exportDatasetToProject(datasetId: String, relativePath: String) = viewModelScope.launch {
    runCatching {
      val out = registry.datasetService.exportToProject(datasetId, relativePath, EventSource.UI)
      _statusMessage.value = "Exported dataset to $out"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun deleteDataset(datasetId: String) = viewModelScope.launch {
    runCatching {
      if (_datasetPreview.value?.datasetId == datasetId) _datasetPreview.value = null
      registry.datasetService.deleteDataset(datasetId, EventSource.UI)
      _statusMessage.value = "Deleted dataset"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun refreshHardware() = viewModelScope.launch {
    registry.hardwareService.inspectHardware(EventSource.UI)
  }

  fun runBenchmarkJob(modelId: String, methodName: String, backends: List<BackendType>) = viewModelScope.launch {
    runCatching {
      val dummy = listOf(
        RuntimeInputSpec("input_0", TensorDtype.FLOAT32, listOf(1, 4), rawLittleEndianBytes = NpyCodec.floatsToBytes(floatArrayOf(0.1f, 0.2f, 0.3f, 0.4f)))
      )
      val job = registry.benchmarkService.launchBenchmarkJob(modelId, methodName, backends, dummy, source = EventSource.UI)
      _statusMessage.value = "Benchmark job ${job.id} queued"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun runAutomationWorkflow(name: String, pythonStepCode: String, datasetName: String) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    val stepsJson = JSONArray().apply {
      put(JSONObject().put("name", "Create workspace output dir").put("type", "mkdir").put("path", "outputs/workflow"))
      put(JSONObject().put("name", "Execute NumPy script").put("type", "python").put("code", pythonStepCode))
      put(JSONObject().put("name", "Record experiment").put("type", "experiment").put("exp_name", name))
    }.toString()
    val wf = registry.experimentService.saveWorkflow(pid, name, "Automated Python + NumPy + Experiment pipeline", stepsJson, EventSource.UI)
    registry.experimentService.runWorkflowJob(wf.id, EventSource.UI) { _, step ->
      when (step.optString("type")) {
        "mkdir" -> {
          val e = registry.filesystemService.createDirectory(pid, step.getString("path"), EventSource.SYSTEM)
          JSONObject().put("dir", e.relativePath)
        }
        "python" -> {
          val res = registry.pythonEngine.execute(
            PythonExecutionRequest(projectId = pid, code = step.getString("code"), source = EventSource.SYSTEM)
          )
          JSONObject().put("exit_code", res.exitCode).put("stdout", res.stdout)
        }
        "experiment" -> {
          val exp = registry.experimentService.createExperiment(pid, "${step.optString("exp_name")}_$datasetName", source = EventSource.SYSTEM)
          JSONObject().put("experiment_id", exp.id)
        }
        else -> JSONObject()
      }
    }
    _statusMessage.value = "Workflow '$name' started"
  }

  fun cancelJob(jobId: String) = viewModelScope.launch {
    registry.jobService.cancelJob(jobId, EventSource.UI)
  }

  fun toggleMcpServer() = viewModelScope.launch {
    if (mcpServerState.value.running) {
      if (mcpServerState.value.tunnelRunning) {
        registry.cloudflareTunnelService.stopTunnel()
      }
      registry.mcpTransport.stop()
    } else {
      registry.mcpTransport.start()
    }
  }

  fun startCloudflareTunnel() = viewModelScope.launch(Dispatchers.IO) {
    runCatching {
      if (!mcpServerState.value.running) {
        registry.mcpTransport.start()
      }
      val port = mcpServerState.value.port.takeIf { it > 0 } ?: securityPolicy.value.mcpPort
      registry.cloudflareTunnelService.startQuickTunnel(port)
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = "Tunnel failed: ${it.message}"
    }
  }

  fun stopCloudflareTunnel() = viewModelScope.launch(Dispatchers.IO) {
    registry.cloudflareTunnelService.stopTunnel()
  }

  fun setVulkanEnabled(enabled: Boolean) = viewModelScope.launch(Dispatchers.IO) {
    registry.runtimePreferences.setVulkanEnabled(enabled, EventSource.UI)
    reprobeComputeRuntime()
    _statusMessage.value = if (enabled) {
      "Vulkan GPU acceleration switched ON (WGPU when supported)"
    } else {
      "Vulkan switched OFF -> forcing XNNPACK CPU"
    }
  }

  fun reprobeComputeRuntime() = viewModelScope.launch(Dispatchers.IO) {
    val hw = registry.hardwareService.inspectHardware(EventSource.UI)
    val vkOn = registry.runtimePreferences.vulkanEnabled.value
    val probe = BurnNativeBridge.probeRuntime(vkOn)
    registry.stateRepository.updateRuntimeStatus {
      it.copy(
        burnNativeLoaded = probe.nativeLoaded,
        burnVersion = probe.burnVersion,
        vulkanEnabled = vkOn,
        vulkanHardwareSupported = hw.vulkanSupported,
        vulkanWgpuReady = probe.vulkanWgpuReady,
        activeBackend = when {
          vkOn && probe.vulkanWgpuReady -> "Burn Vulkan GPU (WGPU)"
          probe.nativeLoaded -> "Burn Flex CPU / XNNPACK"
          vkOn && hw.vulkanSupported -> "Vulkan HW (Native .so missing -> XNNPACK)"
          else -> "XNNPACK CPU"
        },
        lastDiagnosticOutput = probe.detail,
      )
    }
  }

  fun createTextCorpusDataset(name: String, rawTextLines: String, featureDim: Int = 16) =
    viewModelScope.launch(Dispatchers.IO) {
      val pid = activeProjectId.value ?: return@launch
      runCatching {
        val dim = featureDim.coerceIn(4, 64)
        val lines = rawTextLines.lines().map { it.trim() }.filter { it.isNotEmpty() }
        require(lines.isNotEmpty()) { "Enter at least one text line (optional 'label|text')" }
        val headers = List(dim) { "f$it" } + listOf("raw_text", "label")
        val rows = lines.map { line ->
          val (label, text) = if ("|" in line) {
            val parts = line.split("|", limit = 2)
            parts[0].trim().ifEmpty { "text" } to parts[1].trim()
          } else {
            "text" to line
          }
          val vec = MultimodalFeatureExtractor.extractTextFeatures(text, dim)
          vec.map { "%.5f".format(it) } + listOf(text, label)
        }
        val ds = registry.datasetService.createCsvDatasetFromRows(
          projectId = pid,
          name = name.trim().ifEmpty { "text_corpus_${lines.size}" },
          headers = headers,
          rows = rows,
          source = EventSource.UI,
        )
        _datasetPreview.value = registry.datasetService.previewDataset(ds.id)
        _statusMessage.value = "Created text corpus '${ds.name}' (${rows.size} rows, ${dim}D features)"
      }.onFailure {
        _lastError.value = it.message
        _statusMessage.value = "Text dataset failed: ${it.message}"
      }
    }

  fun importImageDatasetSample(uri: Uri, label: String, datasetName: String, featureDim: Int = 16) =
    viewModelScope.launch(Dispatchers.IO) {
      runCatching {
        val (vec, sizeStr) = MultimodalFeatureExtractor.extractImageFeaturesFromUri(
          context = getApplication(),
          uri = uri,
          featureDim = featureDim,
        )
        appendSampleRowInternal(
          datasetName = datasetName.ifBlank { "vision_samples" },
          features = vec,
          label = label.ifBlank { "image" },
          modality = "image:$sizeStr",
        )
        _statusMessage.value = "Extracted image sample ($sizeStr) into '$datasetName'"
      }.onFailure {
        _lastError.value = it.message
        _statusMessage.value = "Image extraction failed: ${it.message}"
      }
    }

  fun importVideoDatasetSamples(uri: Uri, label: String, datasetName: String, featureDim: Int = 16) =
    viewModelScope.launch(Dispatchers.IO) {
      runCatching {
        val (_, frames, summary) = MultimodalFeatureExtractor.extractVideoFeaturesFromUri(
          context = getApplication(),
          uri = uri,
          featureDim = featureDim,
          frameSamples = 6,
        )
        require(frames.isNotEmpty()) { "Unable to decode video frames from selected clip" }
        val targetName = datasetName.ifBlank { "video_frames" }
        frames.forEach { (tsMs, vec) ->
          appendSampleRowInternal(
            datasetName = targetName,
            features = vec,
            label = label.ifBlank { "video" },
            modality = "video@${tsMs}ms",
          )
        }
        _statusMessage.value = "Extracted $summary into '$targetName'"
      }.onFailure {
        _lastError.value = it.message
        _statusMessage.value = "Video extraction failed: ${it.message}"
      }
    }

  fun appendLiveStreamSample(datasetName: String, features: FloatArray, label: String, modality: String) =
    viewModelScope.launch(Dispatchers.IO) {
      runCatching {
        appendSampleRowInternal(
          datasetName = datasetName.ifBlank { "${modality}_stream" },
          features = features,
          label = label.ifBlank { modality },
          modality = modality,
        )
      }.onFailure {
        _lastError.value = it.message
      }
    }

  private suspend fun appendSampleRowInternal(
    datasetName: String,
    features: FloatArray,
    label: String,
    modality: String,
  ) {
    val pid = activeProjectId.value ?: throw IllegalStateException("No active project")
    val headers = List(features.size) { "f$it" } + listOf("modality", "label")
    val newRow = features.map { "%.5f".format(it) } + listOf(modality, label)
    val existing = datasets.value.firstOrNull {
      it.projectId == pid && it.name.equals(datasetName.trim(), ignoreCase = true) && it.format.equals("csv", true)
    }
    if (existing != null) {
      val prev = registry.datasetService.previewDataset(existing.id, offset = 0, limit = 5000)
      val mergedHeaders = if (prev.headers.size == headers.size) prev.headers else headers
      val updated = registry.datasetService.updateDatasetRows(existing.id, mergedHeaders, prev.rows + listOf(newRow), EventSource.UI)
      _datasetPreview.value = registry.datasetService.previewDataset(updated.id)
    } else {
      val created = registry.datasetService.createCsvDatasetFromRows(pid, datasetName.trim(), headers, listOf(newRow), EventSource.UI)
      _datasetPreview.value = registry.datasetService.previewDataset(created.id)
    }
  }

  fun dispatchLocalMcpJsonRpc(method: String, paramsJson: String) = viewModelScope.launch {
    val payload = JSONObject().apply {
      put("jsonrpc", "2.0")
      put("id", "studio-${System.currentTimeMillis()}")
      put("method", method)
      if (paramsJson.isNotBlank()) {
        put("params", JSONObject(paramsJson))
      }
    }.toString()
    _mcpToolOutput.value = registry.mcpServer.handleJsonRpc(payload, clientLabel = "in-app-inspector")
  }

  fun updateSecurityPolicy(transform: (SecurityPolicy) -> SecurityPolicy) = viewModelScope.launch {
    val wasRemote = securityPolicy.value.remoteAccessEnabled
    val wasPort = securityPolicy.value.mcpPort
    registry.securityService.updatePolicy(EventSource.UI, transform)
    val now = registry.securityService.policy.value
    if (now.remoteAccessEnabled != wasRemote || now.mcpPort != wasPort) {
      registry.mcpTransport.restart()
    }
  }

  fun rotateMcpToken() = viewModelScope.launch {
    registry.securityService.rotateAuthToken()
    _statusMessage.value = "Rotated MCP bearer token"
  }

  fun resolveApproval(approvalId: String, approved: Boolean) {
    registry.securityService.resolveApproval(approvalId, approved)
  }

  fun exportActiveProjectBundle() = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      val zip = registry.projectService.exportProject(pid)
      _statusMessage.value = "Exported bundle to ${zip.name} (${zip.length()} bytes)"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun refreshStorageBreakdown() = viewModelScope.launch(Dispatchers.IO) {
    _storageBreakdown.value = registry.filesystemService.computeStorageBreakdown()
  }

  private fun copyUriToTempFile(context: Context, uri: Uri, tempDir: File): File {
    var displayName = "imported_${System.currentTimeMillis()}"
    context.contentResolver.query(uri, null, null, null, null)?.use { cursor ->
      val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
      if (idx >= 0 && cursor.moveToFirst()) {
        displayName = cursor.getString(idx) ?: displayName
      }
    }
    val safeName = displayName.replace(Regex("[^a-zA-Z0-9._\\-]"), "_")
    val dest = File(tempDir, safeName)
    context.contentResolver.openInputStream(uri)?.use { input ->
      FileOutputStream(dest).use { output -> input.copyTo(output) }
    } ?: throw IllegalStateException("Unable to open selected URI")
    return dest
  }

  // ---- Training & Model Creation Laboratory ----

  fun createStarterTabularDataset() = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      val headers = listOf("sepal_len", "sepal_wid", "petal_len", "petal_wid", "species")
      val rows = listOf(
        listOf("5.1", "3.5", "1.4", "0.2", "setosa"),
        listOf("4.9", "3.0", "1.4", "0.2", "setosa"),
        listOf("4.7", "3.2", "1.3", "0.2", "setosa"),
        listOf("5.0", "3.6", "1.4", "0.2", "setosa"),
        listOf("5.4", "3.9", "1.7", "0.4", "setosa"),
        listOf("4.6", "3.4", "1.4", "0.3", "setosa"),
        listOf("5.0", "3.4", "1.5", "0.2", "setosa"),
        listOf("4.4", "2.9", "1.4", "0.2", "setosa"),
        listOf("7.0", "3.2", "4.7", "1.4", "versicolor"),
        listOf("6.4", "3.2", "4.5", "1.5", "versicolor"),
        listOf("6.9", "3.1", "4.9", "1.5", "versicolor"),
        listOf("5.5", "2.3", "4.0", "1.3", "versicolor"),
        listOf("6.5", "2.8", "4.6", "1.5", "versicolor"),
        listOf("5.7", "2.8", "4.5", "1.3", "versicolor"),
        listOf("6.3", "3.3", "4.7", "1.6", "versicolor"),
        listOf("4.9", "2.4", "3.3", "1.0", "versicolor"),
        listOf("6.3", "3.3", "6.0", "2.5", "virginica"),
        listOf("5.8", "2.7", "5.1", "1.9", "virginica"),
        listOf("7.1", "3.0", "5.9", "2.1", "virginica"),
        listOf("6.3", "2.9", "5.6", "1.8", "virginica"),
        listOf("6.5", "3.0", "5.8", "2.2", "virginica"),
        listOf("7.6", "3.0", "6.6", "2.1", "virginica"),
        listOf("6.7", "2.5", "5.8", "1.8", "virginica"),
        listOf("7.2", "3.6", "6.1", "2.5", "virginica"),
      )
      val d = registry.datasetService.createDatasetFromSpec(
        projectId = pid,
        name = "iris_starter_24",
        format = "csv",
        headers = headers,
        rows = rows,
        source = EventSource.UI,
      )
      _statusMessage.value = "Created dataset '${d.name}' (${d.rowCount} rows, 3 classes)"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun createTrainingModel(
    name: String,
    framework: String,
    architectureType: String,
    inputDim: Int,
    outputDim: Int,
    layers: List<TrainingLayerSpec>,
    lossFunction: String,
    optimizerType: String,
    pythonCode: String? = null,
    notes: String = "",
  ) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      val m = registry.trainingService.createTrainingModel(
        projectId = pid,
        name = name,
        framework = framework,
        architectureType = architectureType,
        inputDim = inputDim,
        outputDim = outputDim,
        layers = layers,
        lossFunction = lossFunction,
        optimizerType = optimizerType,
        pythonCode = pythonCode,
        notes = notes,
        source = EventSource.UI,
      )
      _statusMessage.value = "Created trainable model '${m.name}' (${m.parameterCount} params)"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun updateTrainingModelCode(modelId: String, code: String) = viewModelScope.launch {
    runCatching {
      registry.trainingService.updateTrainingModel(modelId = modelId, pythonDefinitionCode = code, source = EventSource.UI)
      _statusMessage.value = "Updated Python model definition"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun startTrainingJob(
    trainingModelId: String,
    datasetId: String,
    featureColumns: List<String>,
    labelColumn: String,
    splitConfig: SplitConfig,
    hyperparams: TrainingHyperparams,
    enginePath: String,
    resumeCheckpointId: String? = null,
  ) = viewModelScope.launch {
    val pid = activeProjectId.value ?: return@launch
    runCatching {
      val job = registry.trainingService.startTraining(
        projectId = pid,
        trainingModelId = trainingModelId,
        datasetId = datasetId,
        featureColumns = featureColumns,
        labelColumn = labelColumn,
        splitConfig = splitConfig,
        hyperparams = hyperparams,
        enginePath = enginePath,
        resumeFromCheckpointId = resumeCheckpointId,
        waitForCompletion = false,
        source = EventSource.UI,
      )
      _statusMessage.value = "Training started (${job.id})"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun pauseTrainingJob(jobId: String) = viewModelScope.launch {
    registry.trainingService.pauseTraining(jobId, EventSource.UI)
  }

  fun resumeTrainingJob(jobId: String) = viewModelScope.launch {
    runCatching {
      registry.trainingService.resumeTraining(jobId, EventSource.UI)
      _statusMessage.value = "Resuming training..."
    }.onFailure { _statusMessage.value = it.message }
  }

  fun stopTrainingJob(jobId: String) = viewModelScope.launch {
    registry.trainingService.stopTraining(jobId, EventSource.UI)
    _statusMessage.value = "Stopping training job..."
  }

  fun saveManualCheckpoint(trainingModelId: String, jobId: String = "") = viewModelScope.launch {
    runCatching {
      val c = registry.trainingService.saveManualCheckpoint(trainingModelId, jobId, EventSource.UI)
      _statusMessage.value = "Saved checkpoint ${c.id} (ep ${c.epoch})"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun loadTrainingCheckpoint(checkpointId: String) = viewModelScope.launch {
    runCatching {
      val ckpt = registry.trainingService.loadCheckpoint(checkpointId, EventSource.UI)
      _statusMessage.value = "Loaded checkpoint epoch=${ckpt.epoch} (${ckpt.layers.size} layers)"
    }.onFailure { _statusMessage.value = it.message }
  }

  fun evaluateTrainingModel(
    trainingModelId: String,
    checkpointId: String? = null,
    datasetId: String? = null,
    splitName: String = "test",
  ) = viewModelScope.launch {
    runCatching {
      val res = registry.trainingService.evaluateModel(
        trainingModelId = trainingModelId,
        checkpointId = checkpointId,
        datasetId = datasetId,
        splitName = splitName,
        source = EventSource.UI,
      )
      _lastTrainingEval.value = res
      _statusMessage.value = "Evaluated $splitName: loss=${"%.4f".format(res.loss)}, acc=${"%.1f".format(res.accuracy * 100)}%"
    }.onFailure {
      _lastError.value = it.message
      _statusMessage.value = it.message
    }
  }

  fun exportTrainedModel(
    trainingModelId: String,
    checkpointId: String? = null,
    inputSpec: ExportInputSpec,
    registerInLibrary: Boolean = true,
  ) = viewModelScope.launch {
    _isExportingModel.value = true
    try {
      val res = registry.modelExportService.exportTrainedModel(
        trainingModelId = trainingModelId,
        checkpointId = checkpointId,
        inputSpec = inputSpec,
        registerInLibrary = registerInLibrary,
        source = EventSource.UI,
      )
      _lastExportResult.value = res
      if (res.registeredModelId.isNotBlank()) {
        _selectedInferenceModelId.value = res.registeredModelId
      }
      _statusMessage.value = "Exported '${res.registeredModelName}' (${res.artifactFormat})"
    } catch (t: Throwable) {
      _lastError.value = t.message
      _statusMessage.value = "Export failed: ${t.message}"
    } finally {
      _isExportingModel.value = false
    }
  }
}
