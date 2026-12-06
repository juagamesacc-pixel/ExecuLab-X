package com.example.execlab.mcp.resources

import com.example.execlab.core.common.EventSource
import com.example.execlab.core.permissions.SecurityService
import com.example.execlab.data.repositories.AppStateRepository
import com.example.execlab.executorch.hardware.HardwareService
import com.example.execlab.mcp.registry.McpJsonRpcException
import com.example.execlab.mcp.registry.McpResourceDefinition
import com.example.execlab.python.runtime.ChaquopyPythonEngine
import org.json.JSONArray
import org.json.JSONObject

class McpResourceProvider(
  private val stateRepository: AppStateRepository,
  private val hardwareService: HardwareService,
  private val pythonEngine: ChaquopyPythonEngine,
  private val securityService: SecurityService,
) {
  val resources: List<McpResourceDefinition> = listOf(
    McpResourceDefinition(
      uri = "execlab://app/status",
      name = "Application Status",
      description = "Live status of active project, Python/NumPy runtime, Rust Burn/Vulkan, MCP server, and Cloudflare tunnel.",
    ) {
      val rt = stateRepository.runtimeStatus.value
      val mcp = stateRepository.mcpServerState.value
      JSONObject().apply {
        put("active_project_id", stateRepository.activeProjectId.value)
        put("python_ready", rt.pythonReady)
        put("python_version", rt.pythonVersion)
        put("numpy_available", rt.numpyAvailable)
        put("numpy_version", rt.numpyVersion)
        put("burn_native_loaded", rt.burnNativeLoaded)
        put("burn_version", rt.burnVersion)
        put("vulkan_enabled", rt.vulkanEnabled)
        put("vulkan_wgpu_ready", rt.vulkanWgpuReady)
        put("active_backend", rt.activeBackend)
        put("mcp_running", mcp.running)
        put("mcp_endpoint", "http://${mcp.host}:${mcp.port}/mcp")
        put("tunnel_running", mcp.tunnelRunning)
        put("tunnel_url", mcp.tunnelUrl ?: JSONObject.NULL)
      }.toString(2)
    },
    McpResourceDefinition(
      uri = "execlab://hardware/info",
      name = "Hardware Information",
      description = "Detected CPU, ABI, GPU, Vulkan, delegates, RAM, and thermals.",
    ) {
      val hw = hardwareService.hardwareProfile.value ?: hardwareService.inspectHardware(EventSource.MCP)
      JSONObject().apply {
        put("device_model", hw.deviceModel)
        put("android_version", hw.androidVersion)
        put("api_level", hw.apiLevel)
        put("primary_abi", hw.primaryAbi)
        put("cpu_cores", hw.cpuCores)
        put("cpu_hardware", hw.cpuHardware)
        put("gpu_renderer", hw.gpuRenderer)
        put("vulkan_supported", hw.vulkanSupported)
        put("vulkan_version", hw.vulkanVersionString)
        put("available_ram_mb", hw.availableRamMb)
        put("total_ram_mb", hw.totalRamMb)
        put("backends", JSONArray(hw.availableBackends.map {
          JSONObject().put("id", it.backend.wireName).put("hardware_present", it.hardwarePresent).put("compiled_in", it.runtimeDelegateCompiledIn).put("note", it.note)
        }))
      }.toString(2)
    },
    McpResourceDefinition(
      uri = "execlab://models/registry",
      name = "Model Registry",
      description = "All registered Burn weight artifacts and bundles with validation and load states.",
    ) {
      JSONArray(stateRepository.models.value.map { m ->
        JSONObject().apply {
          put("id", m.id)
          put("name", m.name)
          put("format", m.format)
          put("size_bytes", m.fileSizeBytes)
          put("selected_backend", m.selectedBackend)
          put("load_status", m.loadStatus)
          put("validation_status", m.validationStatus)
          put("methods", JSONArray(m.methodsJson))
          put("revision", m.revision)
        }
      }).toString(2)
    },
    McpResourceDefinition(
      uri = "execlab://projects/tree",
      name = "Project Tree",
      description = "All projects and files inside the active workspace.",
    ) {
      JSONObject().apply {
        put("active_project_id", stateRepository.activeProjectId.value)
        put("projects", JSONArray(stateRepository.projects.value.map { p ->
          JSONObject().put("id", p.id).put("name", p.name).put("backend", p.activeBackend).put("revision", p.revision)
        }))
        put("active_files", JSONArray(stateRepository.activeProjectFiles.value.map { f ->
          JSONObject().put("path", f.relativePath).put("is_directory", f.isDirectory).put("size_bytes", f.sizeBytes).put("modified_by", f.lastModifiedBy)
        }))
      }.toString(2)
    },
    McpResourceDefinition(
      uri = "execlab://python/packages",
      name = "Python Packages",
      description = "Installed Python packages and curated Android compatibility catalog.",
    ) {
      JSONObject().apply {
        put("installed", JSONArray(pythonEngine.installedPackages.value.map {
          JSONObject().put("name", it.name).put("version", it.version)
        }))
        put("catalog", JSONArray(pythonEngine.getCuratedCatalog().map {
          JSONObject().put("name", it.name).put("wheel_type", it.wheelType).put("compatibility", it.pythonCompatibility)
        }))
      }.toString(2)
    },
    McpResourceDefinition(
      uri = "execlab://runtime/capabilities",
      name = "Runtime Capabilities",
      description = "Enabled MCP capabilities and runtime execution limits.",
    ) {
      val p = securityService.policy.value
      JSONObject().apply {
        put("mcp_python", p.mcpPythonEnabled)
        put("mcp_model", p.mcpModelEnabled)
        put("mcp_filesystem", p.mcpFilesystemEnabled)
        put("mcp_hardware", p.mcpHardwareEnabled)
        put("network_for_mcp_python_default", p.mcpNetworkForPythonDefault)
        put("require_approval_for_mcp_python", p.requireApprovalForMcpPython)
        put("default_timeout_sec", p.defaultPythonTimeoutSec)
      }.toString(2)
    },
    McpResourceDefinition(
      uri = "execlab://inference/sessions",
      name = "Active Inference Sessions",
      description = "Stateful on-device inference sessions.",
    ) {
      JSONArray().toString(2)
    },
    McpResourceDefinition(
      uri = "execlab://jobs/active",
      name = "Jobs Queue",
      description = "Recent and active background jobs.",
    ) {
      JSONArray(stateRepository.jobs.value.take(50).map { j ->
        JSONObject().put("id", j.id).put("type", j.type).put("title", j.title).put("status", j.status).put("progress", j.progress)
      }).toString(2)
    },
    McpResourceDefinition(
      uri = "execlab://experiments/history",
      name = "Experiment History",
      description = "Saved experiments and metrics.",
    ) {
      JSONArray(stateRepository.experiments.value.map { e ->
        JSONObject().put("id", e.id).put("name", e.name).put("latency_ms", e.latencyMs).put("backend", e.backendActual)
      }).toString(2)
    },
    McpResourceDefinition(
      uri = "execlab://runtime/logs",
      name = "Runtime Logs & Events",
      description = "Recent synchronized application events.",
    ) {
      JSONArray(stateRepository.liveEvents.value.take(50).map { ev ->
        JSONObject().put("seq", ev.sequence).put("type", ev.type.name).put("source", ev.source.wireName).put("summary", ev.summary).put("timestamp_ms", ev.timestampMs)
      }).toString(2)
    },
    McpResourceDefinition(
      uri = "execlab://app/config",
      name = "Application Configuration",
      description = "Current security & server configuration (secrets redacted).",
    ) {
      val p = securityService.policy.value
      JSONObject().apply {
        put("mcp_port", p.mcpPort)
        put("localhost_only", p.localhostOnly)
        put("remote_access_enabled", p.remoteAccessEnabled)
        put("auth_enabled", p.authEnabled)
        put("secret_redaction_enabled", p.secretRedactionEnabled)
      }.toString(2)
    },
    McpResourceDefinition(
      uri = "execlab://training/models",
      name = "Training Model Architectures",
      description = "All trainable model projects, architectures, and export links.",
    ) {
      JSONArray(stateRepository.trainingModels.value.map { m ->
        JSONObject().put("id", m.id).put("name", m.name).put("framework", m.framework).put("architecture", m.architectureType).put("status", m.status).put("params", m.parameterCount)
      }).toString(2)
    },
    McpResourceDefinition(
      uri = "execlab://training/jobs",
      name = "Training Jobs",
      description = "Active and historical training runs with live loss and accuracy.",
    ) {
      JSONArray(stateRepository.trainingJobs.value.map { j ->
        JSONObject().put("id", j.id).put("model_id", j.trainingModelId).put("status", j.status).put("epoch", j.currentEpoch).put("total_epochs", j.totalEpochs).put("val_loss", j.valLoss).put("val_acc", j.valAccuracy)
      }).toString(2)
    },
    McpResourceDefinition(
      uri = "execlab://training/checkpoints",
      name = "Training Checkpoints",
      description = "Saved model training checkpoints.",
    ) {
      JSONArray(stateRepository.trainingCheckpoints.value.map { c ->
        JSONObject().put("id", c.id).put("model_id", c.trainingModelId).put("epoch", c.epoch).put("val_loss", c.valLoss).put("is_best", c.isBest)
      }).toString(2)
    },
  )

  fun listResourcesJson(): JSONArray {
    val arr = JSONArray()
    resources.forEach { r ->
      arr.put(JSONObject().apply {
        put("uri", r.uri)
        put("name", r.name)
        put("description", r.description)
        put("mimeType", r.mimeType)
      })
    }
    return arr
  }

  suspend fun readResource(uri: String): Pair<String, String> {
    val res = resources.firstOrNull { it.uri == uri }
      ?: throw McpJsonRpcException(McpJsonRpcException.INVALID_PARAMS, "Unknown MCP resource URI: $uri")
    return res.mimeType to res.reader()
  }
}
