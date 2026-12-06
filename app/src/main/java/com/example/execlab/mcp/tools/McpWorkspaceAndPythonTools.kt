package com.example.execlab.mcp.tools

import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.ProjectService
import com.example.execlab.core.filesystem.FilesystemService
import com.example.execlab.data.repositories.AppStateRepository
import com.example.execlab.mcp.registry.McpToolDefinition
import com.example.execlab.mcp.registry.jsonSchema
import com.example.execlab.mcp.registry.prop
import com.example.execlab.python.runtime.ChaquopyPythonEngine
import com.example.execlab.python.runtime.PythonExecutionMode
import com.example.execlab.python.runtime.PythonExecutionRequest
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

class McpWorkspaceAndPythonTools(
  private val projectService: ProjectService,
  private val filesystemService: FilesystemService,
  private val pythonEngine: ChaquopyPythonEngine,
  private val stateRepository: AppStateRepository,
) {
  private fun resolveProjectId(args: JSONObject): String =
    args.optString("project_id").takeIf { it.isNotBlank() }
      ?: stateRepository.activeProjectId.value
      ?: throw IllegalArgumentException("No active project and project_id not provided")

  fun buildTools(): List<McpToolDefinition> = listOf(
    // ---- Project Tools (Part VIII 9.1) ----
    McpToolDefinition(
      name = "project.create",
      category = "project",
      description = "Create a new AI lab project workspace.",
      inputSchema = jsonSchema(
        mapOf("name" to prop("string", "Project name"), "description" to prop("string", "Description")),
        required = listOf("name"),
      ),
    ) { args ->
      val p = projectService.createProject(args.getString("name"), args.optString("description", ""), source = EventSource.MCP)
      JSONObject().put("id", p.id).put("name", p.name).put("revision", p.revision)
    },
    McpToolDefinition(
      name = "project.list",
      category = "project",
      description = "List all projects in ExecuLab X.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      val arr = JSONArray()
      projectService.listProjects().forEach { p ->
        arr.put(JSONObject().put("id", p.id).put("name", p.name).put("active_backend", p.activeBackend).put("revision", p.revision))
      }
      JSONObject().put("projects", arr).put("active_project_id", stateRepository.activeProjectId.value)
    },
    McpToolDefinition(
      name = "project.get",
      category = "project",
      description = "Get detailed metadata for a project.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"))),
    ) { args ->
      val pid = resolveProjectId(args)
      val p = projectService.getProject(pid) ?: throw IllegalArgumentException("Project not found: $pid")
      JSONObject().put("id", p.id).put("name", p.name).put("description", p.description).put("active_backend", p.activeBackend).put("revision", p.revision)
    },
    McpToolDefinition(
      name = "project.open",
      category = "project",
      description = "Open and switch the active project in the UI and backend state.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID")), required = listOf("project_id")),
    ) { args ->
      val pid = args.getString("project_id")
      val p = projectService.getProject(pid) ?: throw IllegalArgumentException("Project not found: $pid")
      projectService.selectProject(pid)
      JSONObject().put("id", p.id).put("name", p.name).put("active_backend", p.activeBackend).put("opened", true)
    },
    McpToolDefinition(
      name = "project.get_state",
      category = "project",
      description = "Get complete active workspace state snapshot for a project.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"))),
    ) { args ->
      val pid = resolveProjectId(args)
      val p = projectService.getProject(pid) ?: throw IllegalArgumentException("Project not found: $pid")
      val files = filesystemService.listDirectory(pid, "")
      JSONObject().apply {
        put("id", p.id)
        put("name", p.name)
        put("description", p.description)
        put("active_backend", p.activeBackend)
        put("revision", p.revision)
        put("root_entries_count", files.size)
        put("models_count", stateRepository.models.value.count { it.projectId == pid })
        put("datasets_count", stateRepository.datasets.value.count { it.projectId == pid })
        put("experiments_count", stateRepository.experiments.value.count { it.projectId == pid })
        put("tensors_count", stateRepository.tensors.value.count { it.projectId == pid })
      }
    },
    McpToolDefinition(
      name = "project.update",
      category = "project",
      description = "Update project metadata or active backend.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "name" to prop("string", "New name"), "description" to prop("string", "Description"), "active_backend" to prop("string", "Backend wire name"), "expected_revision" to prop("integer", "Optimistic lock revision"))),
    ) { args ->
      val pid = resolveProjectId(args)
      val rev = if (args.has("expected_revision")) args.getLong("expected_revision") else null
      val updated = projectService.updateProject(
        projectId = pid,
        name = args.optString("name").takeIf { it.isNotBlank() },
        description = if (args.has("description")) args.getString("description") else null,
        activeBackend = args.optString("active_backend").takeIf { it.isNotBlank() },
        expectedRevision = rev,
        source = EventSource.MCP,
      )
      JSONObject().put("id", updated.id).put("name", updated.name).put("active_backend", updated.activeBackend).put("revision", updated.revision)
    },
    McpToolDefinition(
      name = "project.rename",
      category = "project",
      description = "Rename an existing project.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "name" to prop("string", "New name")), required = listOf("name")),
    ) { args ->
      val updated = projectService.renameProject(resolveProjectId(args), args.getString("name"), EventSource.MCP)
      JSONObject().put("id", updated.id).put("name", updated.name).put("revision", updated.revision)
    },
    McpToolDefinition(
      name = "project.delete",
      category = "project",
      description = "Delete a project and its workspace files.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID")), required = listOf("project_id")),
    ) { args ->
      val ok = projectService.deleteProject(args.getString("project_id"), EventSource.MCP)
      JSONObject().put("deleted", ok)
    },
    McpToolDefinition(
      name = "project.export",
      category = "project",
      description = "Export a project workspace into a portable ZIP bundle.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"))),
    ) { args ->
      val zip = projectService.exportProject(resolveProjectId(args))
      JSONObject().put("bundle_path", zip.absolutePath).put("size_bytes", zip.length())
    },
    McpToolDefinition(
      name = "project.import",
      category = "project",
      description = "Import a project ZIP bundle from a local path.",
      inputSchema = jsonSchema(mapOf("zip_path" to prop("string", "Path to ZIP bundle"), "name" to prop("string", "Project name")), required = listOf("zip_path")),
    ) { args ->
      val p = projectService.importProject(File(args.getString("zip_path")), args.optString("name", "Imported Project"), EventSource.MCP)
      JSONObject().put("id", p.id).put("name", p.name)
    },

    // ---- Filesystem Tools (Part VIII 9.2) ----
    McpToolDefinition(
      name = "filesystem.list",
      category = "filesystem",
      description = "List files and directories inside a project workspace.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Relative directory"))),
    ) { args ->
      val pid = resolveProjectId(args)
      val entries = filesystemService.listDirectory(pid, args.optString("path", ""))
      JSONObject().put("project_id", pid).put("entries", JSONArray(entries.map { e ->
        JSONObject().put("path", e.relativePath).put("name", e.name).put("is_directory", e.isDirectory).put("size_bytes", e.sizeBytes).put("revision", e.revision).put("modified_by", e.lastModifiedBy)
      }))
    },
    McpToolDefinition(
      name = "filesystem.read",
      category = "filesystem",
      description = "Read file content or line range from the project workspace.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Relative file path"), "start_line" to prop("integer", "1-based start line"), "end_line" to prop("integer", "1-based end line")), required = listOf("path")),
    ) { args ->
      val pid = resolveProjectId(args)
      val path = args.getString("path")
      val start = if (args.has("start_line")) args.getInt("start_line") else null
      val end = if (args.has("end_line")) args.getInt("end_line") else null
      val text = filesystemService.readFile(pid, path, start, end)
      val meta = filesystemService.getMetadata(pid, path)
      JSONObject().put("path", path).put("content", text).put("revision", meta?.revision ?: 1L)
    },
    McpToolDefinition(
      name = "filesystem.write",
      category = "filesystem",
      description = "Write or update a file inside the project workspace.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Relative file path"), "content" to prop("string", "File content"), "expected_revision" to prop("integer", "Optional revision")), required = listOf("path", "content")),
    ) { args ->
      val pid = resolveProjectId(args)
      val rev = if (args.has("expected_revision")) args.getLong("expected_revision") else null
      val entry = filesystemService.writeFile(pid, args.getString("path"), args.getString("content"), EventSource.MCP, rev)
      JSONObject().put("path", entry.relativePath).put("size_bytes", entry.sizeBytes).put("revision", entry.revision)
    },
    McpToolDefinition(
      name = "filesystem.create",
      category = "filesystem",
      description = "Create a new file or directory (set is_directory=true for folder).",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Relative path"), "content" to prop("string", "Initial content"), "is_directory" to prop("boolean", "Directory flag")), required = listOf("path")),
    ) { args ->
      val pid = resolveProjectId(args)
      val path = args.getString("path")
      val entry = if (args.optBoolean("is_directory", false)) {
        filesystemService.createDirectory(pid, path, EventSource.MCP)
      } else {
        filesystemService.createFile(pid, path, args.optString("content", ""), EventSource.MCP)
      }
      JSONObject().put("path", entry.relativePath).put("is_directory", entry.isDirectory).put("revision", entry.revision)
    },
    McpToolDefinition(
      name = "filesystem.rename",
      category = "filesystem",
      description = "Rename a file or directory.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "from_path" to prop("string", "Existing path"), "to_path" to prop("string", "New path")), required = listOf("from_path", "to_path")),
    ) { args ->
      val entry = filesystemService.renamePath(resolveProjectId(args), args.getString("from_path"), args.getString("to_path"), EventSource.MCP)
      JSONObject().put("path", entry.relativePath).put("revision", entry.revision)
    },
    McpToolDefinition(
      name = "filesystem.move",
      category = "filesystem",
      description = "Move a file or directory within the project workspace.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "from_path" to prop("string", "Source path"), "to_path" to prop("string", "Destination path")), required = listOf("from_path", "to_path")),
    ) { args ->
      val entry = filesystemService.movePath(resolveProjectId(args), args.getString("from_path"), args.getString("to_path"), EventSource.MCP)
      JSONObject().put("path", entry.relativePath).put("revision", entry.revision)
    },
    McpToolDefinition(
      name = "filesystem.delete",
      category = "filesystem",
      description = "Delete a file or directory inside the project workspace.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Path to delete")), required = listOf("path")),
    ) { args ->
      val ok = filesystemService.deletePath(resolveProjectId(args), args.getString("path"), EventSource.MCP)
      JSONObject().put("deleted", ok)
    },
    McpToolDefinition(
      name = "filesystem.search",
      category = "filesystem",
      description = "Search filenames and text content within the project workspace.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "query" to prop("string", "Search query")), required = listOf("query")),
    ) { args ->
      val matches = filesystemService.searchWorkspace(resolveProjectId(args), args.getString("query"))
      JSONObject().put("matches", JSONArray(matches.map { JSONObject().put("path", it.relativePath).put("line", it.lineNumber).put("preview", it.linePreview) }))
    },
    McpToolDefinition(
      name = "filesystem.get_metadata",
      category = "filesystem",
      description = "Get file size, hash, MIME type, and revision metadata.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Relative path")), required = listOf("path")),
    ) { args ->
      val meta = filesystemService.getMetadata(resolveProjectId(args), args.getString("path"))
        ?: throw IllegalArgumentException("Path not found")
      JSONObject().put("id", meta.id).put("path", meta.relativePath).put("size_bytes", meta.sizeBytes).put("sha256", meta.sha256).put("mime_type", meta.mimeType).put("revision", meta.revision)
    },

    // ---- Direct Python Tools (Part VII 8.1 — all 17 tools) ----
    McpToolDefinition(
      name = "python.execute",
      category = "python",
      description = "Execute supplied Python code directly using Chaquopy CPython & NumPy (no shell/Bash).",
      inputSchema = jsonSchema(
        mapOf(
          "project_id" to prop("string", "Project ID"),
          "code" to prop("string", "Python source code"),
          "working_directory" to prop("string", "Relative working directory"),
          "arguments" to prop("array", "CLI args passed via sys.argv"),
          "timeout_seconds" to prop("integer", "Timeout in seconds"),
          "session_id" to prop("string", "Optional persistent session ID"),
          "async" to prop("boolean", "If true, returns immediately with a background job_id"),
          "permissions" to prop("object", "Permission scope {filesystem, network}"),
        ),
        required = listOf("code"),
      ),
    ) { args ->
      val pid = resolveProjectId(args)
      val perms = args.optJSONObject("permissions")
      val allowNet = perms?.optBoolean("network", false) ?: false
      val argList = args.optJSONArray("arguments")?.let { a -> List(a.length()) { a.getString(it) } } ?: emptyList()
      val req = PythonExecutionRequest(
        projectId = pid,
        code = args.getString("code"),
        workingDirectory = args.optString("working_directory", ""),
        arguments = argList,
        sessionId = args.optString("session_id").takeIf { it.isNotBlank() },
        timeoutSeconds = args.optInt("timeout_seconds", 30),
        allowNetwork = allowNet,
        mode = PythonExecutionMode.CODE,
        source = EventSource.MCP,
      )
      if (args.optBoolean("async", false)) {
        val job = pythonEngine.executeAsJob(req)
        JSONObject().put("execution_id", req.executionId).put("job_id", job.id).put("status", job.status)
      } else {
        val res = pythonEngine.execute(req)
        pythonResultToJson(res)
      }
    },
    McpToolDefinition(
      name = "python.run_file",
      category = "python",
      description = "Execute a Python script stored in the workspace.",
      inputSchema = jsonSchema(
        mapOf(
          "project_id" to prop("string", "Project ID"),
          "script_path" to prop("string", "Relative script path"),
          "arguments" to prop("array", "Script arguments"),
          "session_id" to prop("string", "Optional persistent session ID"),
          "timeout_seconds" to prop("integer", "Execution timeout"),
        ),
        required = listOf("script_path"),
      ),
    ) { args ->
      val pid = resolveProjectId(args)
      val argList = args.optJSONArray("arguments")?.let { a -> List(a.length()) { a.getString(it) } } ?: emptyList()
      val req = PythonExecutionRequest(
        projectId = pid,
        scriptPath = args.getString("script_path"),
        arguments = argList,
        sessionId = args.optString("session_id").takeIf { it.isNotBlank() },
        timeoutSeconds = args.optInt("timeout_seconds", 30),
        mode = PythonExecutionMode.SCRIPT_FILE,
        source = EventSource.MCP,
      )
      pythonResultToJson(pythonEngine.execute(req))
    },
    McpToolDefinition(
      name = "python.create_file",
      category = "python",
      description = "Create a Python or workspace file.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Relative path"), "content" to prop("string", "Content")), required = listOf("path", "content")),
    ) { args ->
      val e = filesystemService.createFile(resolveProjectId(args), args.getString("path"), args.getString("content"), EventSource.MCP)
      JSONObject().put("path", e.relativePath).put("revision", e.revision)
    },
    McpToolDefinition(
      name = "python.read_file",
      category = "python",
      description = "Read a file or line range from workspace.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Relative path"), "start_line" to prop("integer", "Start line"), "end_line" to prop("integer", "End line")), required = listOf("path")),
    ) { args ->
      val text = filesystemService.readFile(
        resolveProjectId(args),
        args.getString("path"),
        if (args.has("start_line")) args.getInt("start_line") else null,
        if (args.has("end_line")) args.getInt("end_line") else null,
      )
      JSONObject().put("path", args.getString("path")).put("content", text)
    },
    McpToolDefinition(
      name = "python.write_file",
      category = "python",
      description = "Write or replace file content in workspace.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Relative path"), "content" to prop("string", "Content")), required = listOf("path", "content")),
    ) { args ->
      val e = filesystemService.writeFile(resolveProjectId(args), args.getString("path"), args.getString("content"), EventSource.MCP)
      JSONObject().put("path", e.relativePath).put("size_bytes", e.sizeBytes).put("revision", e.revision)
    },
    McpToolDefinition(
      name = "python.rename_path",
      category = "python",
      description = "Rename a file or directory.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "from_path" to prop("string", "Old path"), "to_path" to prop("string", "New path")), required = listOf("from_path", "to_path")),
    ) { args ->
      val e = filesystemService.renamePath(resolveProjectId(args), args.getString("from_path"), args.getString("to_path"), EventSource.MCP)
      JSONObject().put("path", e.relativePath).put("revision", e.revision)
    },
    McpToolDefinition(
      name = "python.move_path",
      category = "python",
      description = "Move a file or directory.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "from_path" to prop("string", "Source path"), "to_path" to prop("string", "Target path")), required = listOf("from_path", "to_path")),
    ) { args ->
      val e = filesystemService.movePath(resolveProjectId(args), args.getString("from_path"), args.getString("to_path"), EventSource.MCP)
      JSONObject().put("path", e.relativePath).put("revision", e.revision)
    },
    McpToolDefinition(
      name = "python.delete_path",
      category = "python",
      description = "Delete a file or directory inside the project workspace.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Relative path")), required = listOf("path")),
    ) { args ->
      JSONObject().put("deleted", filesystemService.deletePath(resolveProjectId(args), args.getString("path"), EventSource.MCP))
    },
    McpToolDefinition(
      name = "python.create_directory",
      category = "python",
      description = "Create a directory in workspace.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Relative dir")), required = listOf("path")),
    ) { args ->
      val e = filesystemService.createDirectory(resolveProjectId(args), args.getString("path"), EventSource.MCP)
      JSONObject().put("path", e.relativePath)
    },
    McpToolDefinition(
      name = "python.list_directory",
      category = "python",
      description = "List directory contents in workspace.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "path" to prop("string", "Relative dir"))),
    ) { args ->
      val entries = filesystemService.listDirectory(resolveProjectId(args), args.optString("path", ""))
      JSONObject().put("entries", JSONArray(entries.map { JSONObject().put("path", it.relativePath).put("is_directory", it.isDirectory).put("size_bytes", it.sizeBytes) }))
    },
    McpToolDefinition(
      name = "python.search_workspace",
      category = "python",
      description = "Search files and text within workspace.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "query" to prop("string", "Query")), required = listOf("query")),
    ) { args ->
      val matches = filesystemService.searchWorkspace(resolveProjectId(args), args.getString("query"))
      JSONObject().put("matches", JSONArray(matches.map { JSONObject().put("path", it.relativePath).put("line", it.lineNumber).put("preview", it.linePreview) }))
    },
    McpToolDefinition(
      name = "python.install_package",
      category = "python",
      description = "Verify or install a compatible Python package through the curated package manager.",
      inputSchema = jsonSchema(mapOf("package" to prop("string", "Package name")), required = listOf("package")),
    ) { args ->
      pythonEngine.installCompatiblePackage(args.getString("package"), EventSource.MCP)
    },
    McpToolDefinition(
      name = "python.list_packages",
      category = "python",
      description = "Return installed Python packages, versions, and curated catalog.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      val diag = pythonEngine.runStartupDiagnostics()
      JSONObject().apply {
        put("python_version", diag.optString("python_short", stateRepository.runtimeStatus.value.pythonVersion))
        put("numpy_version", diag.optString("numpy_version", stateRepository.runtimeStatus.value.numpyVersion))
        put("installed", JSONArray(pythonEngine.installedPackages.value.map { JSONObject().put("name", it.name).put("version", it.version) }))
      }
    },
    McpToolDefinition(
      name = "python.get_execution",
      category = "python",
      description = "Retrieve a previous Python execution result.",
      inputSchema = jsonSchema(mapOf("execution_id" to prop("string", "Execution ID")), required = listOf("execution_id")),
    ) { args ->
      val res = pythonEngine.getExecution(args.getString("execution_id"))
        ?: throw IllegalArgumentException("Execution not found")
      pythonResultToJson(res)
    },
    McpToolDefinition(
      name = "python.cancel_execution",
      category = "python",
      description = "Cancel a running Python script.",
      inputSchema = jsonSchema(mapOf("execution_id" to prop("string", "Execution ID")), required = listOf("execution_id")),
    ) { args ->
      pythonEngine.cancel(args.getString("execution_id"))
      JSONObject().put("cancellation_requested", true)
    },
    McpToolDefinition(
      name = "python.list_sessions",
      category = "python",
      description = "List persistent Python sessions.",
      inputSchema = jsonSchema(emptyMap()),
    ) {
      val list = pythonEngine.listSessions()
      JSONObject().put("sessions", JSONArray(list.map {
        JSONObject().put("id", it.id).put("project_id", it.projectId).put("status", it.status).put("variables_count", it.variablesCount)
      }))
    },
    McpToolDefinition(
      name = "python.reset_session",
      category = "python",
      description = "Reset a named Python session.",
      inputSchema = jsonSchema(mapOf("project_id" to prop("string", "Project ID"), "session_id" to prop("string", "Session ID")), required = listOf("session_id")),
    ) { args ->
      val reset = pythonEngine.resetSession(resolveProjectId(args), args.getString("session_id"), EventSource.MCP)
      JSONObject().put("reset", reset)
    },
  )

  private fun pythonResultToJson(res: com.example.execlab.python.runtime.PythonExecutionResult): JSONObject =
    JSONObject().apply {
      put("execution_id", res.executionId)
      put("exit_status", res.exitCode)
      put("stdout", res.stdout)
      put("stderr", res.stderr)
      put("return_value", res.returnValueJson)
      put("duration_ms", res.durationMs)
      put("files_changed", JSONArray(res.changedFiles))
      put("traceback", res.traceback)
      put("cancelled", res.cancelled)
    }
}
