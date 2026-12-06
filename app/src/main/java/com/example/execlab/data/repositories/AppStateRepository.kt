package com.example.execlab.data.repositories

import com.example.execlab.core.database.AuditEventEntity
import com.example.execlab.core.database.BenchmarkEntity
import com.example.execlab.core.database.DatasetEntity
import com.example.execlab.core.database.ExecuLabDatabase
import com.example.execlab.core.database.ExperimentEntity
import com.example.execlab.core.database.FileEntryEntity
import com.example.execlab.core.database.JobEntity
import com.example.execlab.core.database.McpRequestLogEntity
import com.example.execlab.core.database.ModelEntity
import com.example.execlab.core.database.ProjectEntity
import com.example.execlab.core.database.PythonSessionEntity
import com.example.execlab.core.database.TensorEntity
import com.example.execlab.core.database.TrainingCheckpointEntity
import com.example.execlab.core.database.TrainingJobEntity
import com.example.execlab.core.database.TrainingModelEntity
import com.example.execlab.core.database.WorkflowEntity
import com.example.execlab.core.events.AppEvent
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.events.SyncBadgeState
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.stateIn

data class RuntimeStatusSnapshot(
  val pythonReady: Boolean = false,
  val pythonVersion: String = "Initializing...",
  val numpyAvailable: Boolean = false,
  val numpyVersion: String = "Checking...",
  val burnNativeLoaded: Boolean = false,
  val burnVersion: String = "Burn 0.22 (wgpu + flex)",
  val vulkanEnabled: Boolean = true,
  val vulkanHardwareSupported: Boolean = false,
  val vulkanWgpuReady: Boolean = false,
  val activeBackend: String = "XNNPACK CPU",
  val lastDiagnosticOutput: String = "",
)

data class McpServerRuntimeState(
  val running: Boolean = false,
  val host: String = "127.0.0.1",
  val port: Int = 8765,
  val connectedClients: Int = 0,
  val totalRequests: Long = 0L,
  val lastError: String? = null,
  val tunnelBinaryAvailable: Boolean = false,
  val tunnelRunning: Boolean = false,
  val tunnelUrl: String? = null,
  val tunnelStatus: String = "Stopped",
  val tunnelLastError: String? = null,
  val tunnelLogs: List<String> = emptyList(),
)

@OptIn(ExperimentalCoroutinesApi::class)
class AppStateRepository(
  private val db: ExecuLabDatabase,
  private val eventBus: ApplicationEventBus,
) {
  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

  private val _activeProjectId = MutableStateFlow<String?>(null)
  val activeProjectId: StateFlow<String?> = _activeProjectId.asStateFlow()

  private val _runtimeStatus = MutableStateFlow(RuntimeStatusSnapshot())
  val runtimeStatus: StateFlow<RuntimeStatusSnapshot> = _runtimeStatus.asStateFlow()

  private val _mcpServerState = MutableStateFlow(McpServerRuntimeState())
  val mcpServerState: StateFlow<McpServerRuntimeState> = _mcpServerState.asStateFlow()

  val projects: StateFlow<List<ProjectEntity>> = db.projectDao().observeAll()
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val activeProjectFiles: StateFlow<List<FileEntryEntity>> = _activeProjectId
    .flatMapLatest { pid ->
      if (pid == null) flowOf(emptyList()) else db.fileEntryDao().observeByProject(pid)
    }
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val models: StateFlow<List<ModelEntity>> = db.modelDao().observeAll()
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val tensors: StateFlow<List<TensorEntity>> = db.tensorDao().observeAll()
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val datasets: StateFlow<List<DatasetEntity>> = db.datasetDao().observeAll()
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val experiments: StateFlow<List<ExperimentEntity>> = db.experimentDao().observeAll()
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val benchmarks: StateFlow<List<BenchmarkEntity>> = db.benchmarkDao().observeAll()
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val jobs: StateFlow<List<JobEntity>> = db.jobDao().observeAll()
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val pythonSessions: StateFlow<List<PythonSessionEntity>> = db.pythonSessionDao().observeAll()
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val workflows: StateFlow<List<WorkflowEntity>> = db.workflowDao().observeAll()
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val trainingModels: StateFlow<List<TrainingModelEntity>> = db.trainingModelDao().observeAll()
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val trainingJobs: StateFlow<List<TrainingJobEntity>> = db.trainingJobDao().observeAll()
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val trainingCheckpoints: StateFlow<List<TrainingCheckpointEntity>> = db.trainingCheckpointDao().observeAll()
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val auditEvents: StateFlow<List<AuditEventEntity>> = db.auditEventDao().observeRecent()
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val mcpRequestLogs: StateFlow<List<McpRequestLogEntity>> = db.mcpRequestLogDao().observeRecent()
    .stateIn(scope, SharingStarted.Eagerly, emptyList())

  val liveEvents: StateFlow<List<AppEvent>> = eventBus.recentEvents
  val externalSyncBadge: StateFlow<SyncBadgeState?> = eventBus.lastExternalSync

  fun setActiveProjectId(projectId: String?) {
    _activeProjectId.value = projectId
  }

  fun updateRuntimeStatus(transform: (RuntimeStatusSnapshot) -> RuntimeStatusSnapshot) {
    _runtimeStatus.value = transform(_runtimeStatus.value)
  }

  fun updateMcpServerState(transform: (McpServerRuntimeState) -> McpServerRuntimeState) {
    _mcpServerState.value = transform(_mcpServerState.value)
  }
}
