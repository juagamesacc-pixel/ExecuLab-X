package com.example.execlab.app

import android.content.Context
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.ProjectService
import com.example.execlab.core.database.AuditEventEntity
import com.example.execlab.core.database.ExecuLabDatabase
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.filesystem.FilesystemService
import com.example.execlab.core.jobmanager.JobService
import com.example.execlab.core.permissions.SecurityService
import com.example.execlab.data.repositories.AppStateRepository
import com.example.execlab.executorch.hardware.HardwareService
import com.example.execlab.executorch.runtime.ExecuTorchEngine
import com.example.execlab.feature.datasets.DatasetService
import com.example.execlab.feature.experiments.ExperimentService
import com.example.execlab.mcp.prompts.McpPromptProvider
import com.example.execlab.mcp.registry.McpToolRegistry
import com.example.execlab.mcp.resources.McpResourceProvider
import com.example.execlab.mcp.server.McpServer
import com.example.execlab.mcp.tools.McpModelAndLabTools
import com.example.execlab.mcp.tools.McpTrainingTools
import com.example.execlab.mcp.tools.McpWorkspaceAndPythonTools
import com.example.execlab.mcp.transport.McpHttpTransport
import com.example.execlab.model.benchmarking.BenchmarkService
import com.example.execlab.model.inference.InferenceService
import com.example.execlab.model.registry.ModelService
import com.example.execlab.model.tensor.TensorService
import com.example.execlab.python.bridge.PythonBridge
import com.example.execlab.python.runtime.ChaquopyPythonEngine
import com.example.execlab.python.runtime.PythonExecutionMode
import com.example.execlab.python.runtime.PythonExecutionRequest
import com.example.execlab.training.ModelExportService
import com.example.execlab.training.TrainingService
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.util.concurrent.atomic.AtomicBoolean

class ApplicationServiceRegistry(
  context: Context,
  autoStartServerAndPython: Boolean = true,
) {
  private val appContext = context.applicationContext
  private val appScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private val initialized = AtomicBoolean(false)

  val database: ExecuLabDatabase = ExecuLabDatabase.getInstance(appContext)

  val eventBus: ApplicationEventBus = ApplicationEventBus(
    onPersistEvent = { ev ->
      database.auditEventDao().insert(
        AuditEventEntity(
          eventId = ev.eventId,
          sequence = ev.sequence,
          type = ev.type.name,
          timestampMs = ev.timestampMs,
          projectId = ev.projectId,
          resourceId = ev.resourceId,
          revision = ev.revision,
          source = ev.source.wireName,
          summary = ev.summary,
          payloadJson = JSONObject(ev.payload).toString(),
        )
      )
    }
  )

  val stateRepository = AppStateRepository(database, eventBus)
  val filesystemService = FilesystemService(appContext, database.fileEntryDao(), eventBus)
  val securityService = SecurityService(appContext, eventBus)
  val jobService = JobService(appContext, database.jobDao(), eventBus)
  val projectService = ProjectService(database.projectDao(), filesystemService, stateRepository, eventBus)

  val execuTorchEngine = ExecuTorchEngine()
  val hardwareService = HardwareService(appContext, eventBus)
  val tensorService = TensorService(database.tensorDao(), filesystemService, eventBus)
  val modelService = ModelService(database.modelDao(), filesystemService, execuTorchEngine, eventBus)
  val inferenceService = InferenceService(modelService, execuTorchEngine, tensorService, jobService, stateRepository, eventBus)
  val benchmarkService = BenchmarkService(database.benchmarkDao(), modelService, execuTorchEngine, hardwareService, jobService, eventBus)
  val datasetService = DatasetService(database.datasetDao(), filesystemService, eventBus)
  val experimentService = ExperimentService(database.experimentDao(), database.workflowDao(), filesystemService, jobService, eventBus)

  val trainingService = TrainingService(
    trainingModelDao = database.trainingModelDao(),
    trainingJobDao = database.trainingJobDao(),
    checkpointDao = database.trainingCheckpointDao(),
    datasetService = datasetService,
    filesystemService = filesystemService,
    jobService = jobService,
    eventBus = eventBus,
  )

  val modelExportService = ModelExportService(
    trainingService = trainingService,
    trainingModelDao = database.trainingModelDao(),
    modelService = modelService,
    filesystemService = filesystemService,
    eventBus = eventBus,
  )

  val pythonBridge = PythonBridge(
    projectService = projectService,
    filesystemService = filesystemService,
    modelService = modelService,
    inferenceService = inferenceService,
    tensorService = tensorService,
    datasetService = datasetService,
    hardwareService = hardwareService,
    benchmarkService = benchmarkService,
    experimentService = experimentService,
    jobService = jobService,
    securityService = securityService,
    stateRepository = stateRepository,
    eventBus = eventBus,
    trainingService = trainingService,
  )

  val pythonEngine = ChaquopyPythonEngine(
    context = appContext,
    filesystemService = filesystemService,
    sessionDao = database.pythonSessionDao(),
    jobService = jobService,
    securityService = securityService,
    stateRepository = stateRepository,
    eventBus = eventBus,
    bridge = pythonBridge,
  ).also { engine ->
    trainingService.setPythonExecutor { projectId, code, argsJson ->
      val res = engine.execute(
        PythonExecutionRequest(
          projectId = projectId,
          mode = PythonExecutionMode.CODE,
          code = code,
          arguments = emptyList(),
          source = EventSource.UI,
        )
      )
      res.exitCode to (res.stdout + if (res.traceback.isNotBlank()) "\n${res.traceback}" else "")
    }
  }

  val mcpToolRegistry = McpToolRegistry(securityService).apply {
    registerAll(
      McpWorkspaceAndPythonTools(
        projectService = projectService,
        filesystemService = filesystemService,
        pythonEngine = pythonEngine,
        stateRepository = stateRepository,
      ).buildTools()
    )
    registerAll(
      McpModelAndLabTools(
        filesystemService = filesystemService,
        modelService = modelService,
        inferenceService = inferenceService,
        tensorService = tensorService,
        datasetService = datasetService,
        hardwareService = hardwareService,
        benchmarkService = benchmarkService,
        experimentService = experimentService,
        jobService = jobService,
        securityService = securityService,
        stateRepository = stateRepository,
      ).buildTools()
    )
    registerAll(
      McpTrainingTools(
        trainingService = trainingService,
        modelExportService = modelExportService,
        stateRepository = stateRepository,
      ).buildTools()
    )
  }

  val mcpResourceProvider = McpResourceProvider(
    stateRepository = stateRepository,
    hardwareService = hardwareService,
    pythonEngine = pythonEngine,
    securityService = securityService,
  )

  val mcpPromptProvider = McpPromptProvider()

  val mcpServer = McpServer(
    toolRegistry = mcpToolRegistry,
    resourceProvider = mcpResourceProvider,
    promptProvider = mcpPromptProvider,
    mcpRequestLogDao = database.mcpRequestLogDao(),
    securityService = securityService,
    stateRepository = stateRepository,
    eventBus = eventBus,
  )

  val mcpTransport = McpHttpTransport(
    mcpServer = mcpServer,
    securityService = securityService,
    stateRepository = stateRepository,
    eventBus = eventBus,
  )

  init {
    if (autoStartServerAndPython) {
      initializeAsync()
    }
  }

  fun initializeAsync() {
    if (!initialized.compareAndSet(false, true)) return
    appScope.launch {
      projectService.ensureDefaultProject()
      runCatching { hardwareService.inspectHardware(EventSource.SYSTEM) }
      runCatching {
        stateRepository.updateRuntimeStatus { it.copy(executorchReady = true) }
      }
      runCatching { pythonEngine.runStartupDiagnostics() }
      runCatching { mcpTransport.start() }
    }
  }
}
