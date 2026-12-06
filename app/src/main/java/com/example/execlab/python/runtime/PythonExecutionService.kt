package com.example.execlab.python.runtime

import android.content.Context
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import com.example.execlab.core.common.ApprovalRequiredException
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import com.example.execlab.core.common.JobType
import com.example.execlab.core.database.JobEntity
import com.example.execlab.core.database.PythonSessionDao
import com.example.execlab.core.database.PythonSessionEntity
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.filesystem.FilesystemService
import com.example.execlab.core.jobmanager.JobService
import com.example.execlab.core.permissions.SecurityService
import com.example.execlab.data.repositories.AppStateRepository
import com.example.execlab.python.bridge.PythonBridge
import com.example.execlab.python.packages.CuratedPythonPackage
import com.example.execlab.python.packages.PythonPackageCatalog
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.filter
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.ConcurrentHashMap

enum class PythonExecutionMode {
  CODE,
  SCRIPT_FILE,
}

data class PythonExecutionRequest(
  val executionId: String = IdGenerator.newId("pyexec"),
  val projectId: String,
  val code: String = "",
  val scriptPath: String? = null,
  val workingDirectory: String = "",
  val arguments: List<String> = emptyList(),
  val sessionId: String? = null,
  val timeoutSeconds: Int = 30,
  val allowNetwork: Boolean = false,
  val mode: PythonExecutionMode = if (scriptPath != null) PythonExecutionMode.SCRIPT_FILE else PythonExecutionMode.CODE,
  val source: EventSource = EventSource.UI,
)

data class PythonChartOutput(
  val title: String,
  val kind: String,
  val values: List<Double>,
  val labels: List<String>,
)

data class PythonExecutionResult(
  val executionId: String,
  val projectId: String,
  val exitCode: Int,
  val stdout: String,
  val stderr: String,
  val returnValueJson: String?,
  val durationMs: Double,
  val traceback: String,
  val cancelled: Boolean,
  val changedFiles: List<String>,
  val charts: List<PythonChartOutput> = emptyList(),
  val sessionId: String?,
  val timestampMs: Long = System.currentTimeMillis(),
)

data class PythonExecutionEvent(
  val executionId: String,
  val stream: String,
  val text: String,
  val completed: Boolean = false,
)

class PythonStreamCallback(
  private val onChunk: (stream: String, chunk: String) -> Unit,
) {
  @Suppress("unused")
  fun emit(stream: String, chunk: String) {
    onChunk(stream, chunk)
  }
}

data class InstalledPackageInfo(
  val name: String,
  val version: String,
)

interface PythonExecutionService {
  suspend fun execute(request: PythonExecutionRequest): PythonExecutionResult
  suspend fun cancel(executionId: String)
  fun observeExecution(executionId: String): Flow<PythonExecutionEvent>
}

class ChaquopyPythonEngine(
  private val context: Context,
  private val filesystemService: FilesystemService,
  private val sessionDao: PythonSessionDao,
  private val jobService: JobService,
  private val securityService: SecurityService,
  private val stateRepository: AppStateRepository,
  private val eventBus: ApplicationEventBus,
  private val bridge: PythonBridge,
) : PythonExecutionService {

  private val executionEvents = MutableSharedFlow<PythonExecutionEvent>(extraBufferCapacity = 256)
  private val executionHistoryMap = ConcurrentHashMap<String, PythonExecutionResult>()

  private val _executionHistory = MutableStateFlow<List<PythonExecutionResult>>(emptyList())
  val executionHistory: StateFlow<List<PythonExecutionResult>> = _executionHistory.asStateFlow()

  private val _installedPackages = MutableStateFlow<List<InstalledPackageInfo>>(emptyList())
  val installedPackages: StateFlow<List<InstalledPackageInfo>> = _installedPackages.asStateFlow()

  private val _lastConsoleText = MutableStateFlow("")
  val lastConsoleText: StateFlow<String> = _lastConsoleText.asStateFlow()

  private val _lastCharts = MutableStateFlow<List<PythonChartOutput>>(emptyList())
  val lastCharts: StateFlow<List<PythonChartOutput>> = _lastCharts.asStateFlow()

  @Synchronized
  fun ensureStarted(): Python {
    if (!Python.isStarted()) {
      Python.start(AndroidPlatform(context))
    }
    return Python.getInstance()
  }

  suspend fun runStartupDiagnostics(): JSONObject = withContext(Dispatchers.IO) {
    val result = runCatching {
      val py = ensureStarted()
      val runner = py.getModule("runtime.runner")
      val raw = runner.callAttr("get_runtime_diagnostics").toString()
      val obj = JSONObject(raw)
      val pkgsArr = obj.optJSONArray("packages") ?: JSONArray()
      val pkgList = List(pkgsArr.length()) { i ->
        val p = pkgsArr.getJSONObject(i)
        InstalledPackageInfo(p.getString("name"), p.getString("version"))
      }
      _installedPackages.value = pkgList
      stateRepository.updateRuntimeStatus {
        it.copy(
          pythonReady = true,
          pythonVersion = obj.optString("python_short", "3.11"),
          numpyAvailable = obj.optBoolean("numpy_available", false),
          numpyVersion = obj.optString("numpy_version", "unavailable"),
          lastDiagnosticOutput = raw,
        )
      }
      obj
    }
    result.getOrElse { err ->
      stateRepository.updateRuntimeStatus {
        it.copy(
          pythonReady = false,
          pythonVersion = "Unavailable (${err.message})",
          numpyAvailable = false,
          numpyVersion = "Unavailable",
        )
      }
      JSONObject().put("error", err.message ?: "Python unavailable in host JVM")
    }
  }

  override suspend fun execute(request: PythonExecutionRequest): PythonExecutionResult =
    withContext(Dispatchers.IO) {
      val policy = securityService.policy.value
      val effectiveAllowNetwork = if (request.source == EventSource.MCP) {
        request.allowNetwork && policy.mcpNetworkForPythonDefault
      } else {
        request.allowNetwork
      }

      if (request.source == EventSource.MCP && policy.requireApprovalForMcpPython) {
        val approved = securityService.requestApprovalAndAwait(
          projectId = request.projectId,
          title = "MCP Python execution (${request.scriptPath ?: "inline"})",
          source = EventSource.MCP,
          codePreview = request.code.ifBlank { "Script: ${request.scriptPath}" },
          requestedNetwork = effectiveAllowNetwork,
        )
        if (!approved) {
          throw ApprovalRequiredException(request.executionId, "User denied MCP Python execution")
        }
      }

      val projectRoot = filesystemService.projectDir(request.projectId)
      val workDir = if (request.workingDirectory.isBlank()) {
        projectRoot
      } else {
        filesystemService.resolveSafePath(request.projectId, request.workingDirectory)
      }

      val validatedScriptPath = request.scriptPath?.let { sp ->
        val resolved = filesystemService.resolveSafePath(request.projectId, sp)
        filesystemService.relativePathOf(request.projectId, resolved)
      }

      eventBus.emit(
        type = EventType.PYTHON_EXECUTION_STARTED,
        source = request.source,
        summary = "Python started (${validatedScriptPath ?: "inline"}, session=${request.sessionId ?: "ephemeral"})",
        projectId = request.projectId,
        resourceId = request.executionId,
      )

      val py = ensureStarted()
      val runner = py.getModule("runtime.runner")
      val argsJson = JSONArray(request.arguments).toString()

      _lastConsoleText.value = ""
      val liveConsoleBuffer = StringBuilder()
      val streamCallback = PythonStreamCallback { streamName, chunk ->
        val safeChunk = securityService.redactSecrets(chunk)
        synchronized(liveConsoleBuffer) {
          if (liveConsoleBuffer.length < 32768) {
            if (streamName == "stderr" && !liveConsoleBuffer.endsWith("\n")) {
              liveConsoleBuffer.append("\n[stderr] ")
            }
            liveConsoleBuffer.append(safeChunk)
            _lastConsoleText.value = liveConsoleBuffer.toString()
          }
        }
        executionEvents.tryEmit(PythonExecutionEvent(request.executionId, streamName, safeChunk, completed = false))
      }

      val rawJson = runner.callAttr(
        "execute_code",
        request.executionId,
        request.projectId,
        projectRoot.canonicalPath,
        workDir.canonicalPath,
        request.code,
        validatedScriptPath,
        argsJson,
        request.sessionId,
        effectiveAllowNetwork,
        policy.maxPythonOutputBytes,
        bridge,
        streamCallback,
      ).toString()

      val obj = JSONObject(rawJson)
      val stdout = securityService.redactSecrets(obj.optString("stdout", ""))
      val stderr = securityService.redactSecrets(obj.optString("stderr", ""))
      val tb = securityService.redactSecrets(obj.optString("traceback", ""))
      val exitCode = obj.optInt("exit_code", 0)
      val cancelled = obj.optBoolean("cancelled", false)
      val changedArr = obj.optJSONArray("changed_files") ?: JSONArray()
      val changedFiles = List(changedArr.length()) { changedArr.getString(it) }
      val chartsArr = obj.optJSONArray("charts") ?: JSONArray()
      val charts = List(chartsArr.length()) { i ->
        val c = chartsArr.getJSONObject(i)
        val vArr = c.optJSONArray("values") ?: JSONArray()
        val lArr = c.optJSONArray("labels") ?: JSONArray()
        PythonChartOutput(
          title = c.optString("title", "Python Chart"),
          kind = c.optString("kind", "line"),
          values = List(vArr.length()) { j -> vArr.optDouble(j, 0.0) },
          labels = List(lArr.length()) { j -> lArr.optString(j, j.toString()) },
        )
      }

      // Always synchronize Room file index & emit live UI updates after Python runs
      if (changedFiles.isNotEmpty()) {
        filesystemService.syncProjectIndex(request.projectId, request.source, emitEvents = true)
      }

      // Persist/update named session metadata
      if (!request.sessionId.isNullOrBlank()) {
        val prev = sessionDao.getById(request.sessionId)
        val now = System.currentTimeMillis()
        sessionDao.upsert(
          PythonSessionEntity(
            id = request.sessionId,
            projectId = request.projectId,
            name = prev?.name ?: request.sessionId,
            status = if (exitCode == 0) "READY" else "ERROR",
            variablesCount = obj.optInt("session_vars_count", 0),
            lastExecutionId = request.executionId,
            createdAtMs = prev?.createdAtMs ?: now,
            updatedAtMs = now,
          )
        )
        eventBus.emit(
          type = EventType.PYTHON_SESSION_UPDATED,
          source = request.source,
          summary = "Updated Python session '${request.sessionId}'",
          projectId = request.projectId,
          resourceId = request.sessionId,
        )
      }

      val result = PythonExecutionResult(
        executionId = request.executionId,
        projectId = request.projectId,
        exitCode = exitCode,
        stdout = stdout,
        stderr = stderr,
        returnValueJson = obj.opt("return_value")?.takeIf { it != JSONObject.NULL }?.toString(),
        durationMs = obj.optDouble("duration_ms", 0.0),
        traceback = tb,
        cancelled = cancelled,
        changedFiles = changedFiles,
        charts = charts,
        sessionId = request.sessionId,
      )

      executionHistoryMap[result.executionId] = result
      _executionHistory.update { (listOf(result) + it).take(50) }
      _lastCharts.value = charts
      _lastConsoleText.value = buildString {
        if (stdout.isNotBlank()) append(stdout)
        if (stderr.isNotBlank()) {
          if (isNotEmpty()) append("\n")
          append("[stderr]\n").append(stderr)
        }
      }

      executionEvents.emit(PythonExecutionEvent(request.executionId, "status", "exit=$exitCode", completed = true))

      eventBus.emit(
        type = if (exitCode == 0 && !cancelled) EventType.PYTHON_EXECUTION_COMPLETED else EventType.PYTHON_EXECUTION_FAILED,
        source = request.source,
        summary = "Python exit=$exitCode in ${"%.1f".format(result.durationMs)} ms (${changedFiles.size} files changed)",
        projectId = request.projectId,
        resourceId = result.executionId,
        payload = mapOf(
          "exitCode" to exitCode.toString(),
          "changedCount" to changedFiles.size.toString(),
        ),
      )

      result
    }

  suspend fun executeAsJob(request: PythonExecutionRequest): JobEntity {
    val timeoutMs = request.timeoutSeconds.coerceIn(1, 300) * 1000L
    return jobService.submitJob(
      type = JobType.PYTHON_EXECUTION,
      title = "Python: ${request.scriptPath ?: request.executionId}",
      projectId = request.projectId,
      source = request.source,
      timeoutMs = timeoutMs,
      onCancelHook = {
        runCatching {
          val py = ensureStarted()
          py.getModule("runtime.runner").callAttr("request_cancel", request.executionId)
        }
      },
    ) { ctx ->
      val res = execute(request)
      ctx.log(res.stdout.ifBlank { res.stderr })
      JSONObject().apply {
        put("execution_id", res.executionId)
        put("exit_code", res.exitCode)
        put("stdout", res.stdout)
        put("stderr", res.stderr)
        put("duration_ms", res.durationMs)
        put("changed_files", JSONArray(res.changedFiles))
        put("traceback", res.traceback)
      }.toString()
    }
  }

  override suspend fun cancel(executionId: String) {
    withContext(Dispatchers.IO) {
      runCatching {
        val py = ensureStarted()
        py.getModule("runtime.runner").callAttr("request_cancel", executionId)
      }
    }
  }

  override fun observeExecution(executionId: String): Flow<PythonExecutionEvent> =
    executionEvents.filter { it.executionId == executionId }

  fun getExecution(executionId: String): PythonExecutionResult? = executionHistoryMap[executionId]

  suspend fun listSessions(): List<PythonSessionEntity> = sessionDao.observeAll().first()

  suspend fun resetSession(projectId: String, sessionId: String, source: EventSource = EventSource.UI): Boolean =
    withContext(Dispatchers.IO) {
      val py = ensureStarted()
      val existed: PyObject = py.getModule("runtime.runner").callAttr("reset_session", projectId, sessionId)
      sessionDao.deleteById(sessionId)
      eventBus.emit(
        type = EventType.PYTHON_SESSION_UPDATED,
        source = source,
        summary = "Reset Python session '$sessionId'",
        projectId = projectId,
        resourceId = sessionId,
      )
      existed.toBoolean()
    }

  suspend fun testPackageImport(packageName: String): JSONObject = withContext(Dispatchers.IO) {
    val py = ensureStarted()
    val raw = py.getModule("runtime.runner").callAttr("test_import", packageName).toString()
    JSONObject(raw)
  }

  suspend fun installCompatiblePackage(
    packageName: String,
    source: EventSource = EventSource.UI,
  ): JSONObject = withContext(Dispatchers.IO) {
    val curated: CuratedPythonPackage? = PythonPackageCatalog.curatedPackages.firstOrNull {
      it.name.equals(packageName.trim(), ignoreCase = true)
    }
    val importCheck = testPackageImport(packageName.trim())
    val alreadyImportable = importCheck.optBoolean("ok", false)
    if (alreadyImportable) {
      eventBus.emit(
        type = EventType.PYTHON_PACKAGE_CHANGED,
        source = source,
        summary = "Verified package '$packageName' (${importCheck.optString("version")})",
      )
      return@withContext JSONObject().apply {
        put("package", packageName)
        put("status", "already_installed")
        put("version", importCheck.optString("version"))
      }
    }
    if (curated != null && curated.wheelType == "Chaquopy Native Wheel") {
      return@withContext JSONObject().apply {
        put("package", packageName)
        put("status", "requires_build_wheel")
        put("note", "Native Android C-extension wheels must be pinned in Chaquopy build.gradle.kts pip {} rather than downloaded at runtime.")
      }
    }
    return@withContext JSONObject().apply {
      put("package", packageName)
      put("status", "not_installed")
      put("note", "Package is not bundled in APK site-packages; add to Chaquopy pip {} or place pure-Python module in project workspace.")
    }
  }

  fun getCuratedCatalog(): List<CuratedPythonPackage> = PythonPackageCatalog.curatedPackages

  fun getPythonWorkspaceDiskUsageBytes(): Long {
    val siteDir = File(context.filesDir, "chaquopy")
    if (!siteDir.exists()) return 0L
    return siteDir.walkTopDown().filter { it.isFile }.sumOf { it.length() }
  }
}
