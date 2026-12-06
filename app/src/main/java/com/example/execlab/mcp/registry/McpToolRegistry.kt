package com.example.execlab.mcp.registry

import com.example.execlab.core.common.ApprovalRequiredException
import com.example.execlab.core.common.PathSecurityException
import com.example.execlab.core.common.RevisionConflictException
import com.example.execlab.core.permissions.SecurityService
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.ConcurrentHashMap

class McpToolRegistry(
  private val securityService: SecurityService,
) {
  private val tools = ConcurrentHashMap<String, McpToolDefinition>()

  fun register(tool: McpToolDefinition) {
    tools[tool.name] = tool
  }

  fun registerAll(list: List<McpToolDefinition>) {
    list.forEach { register(it) }
  }

  fun listTools(): List<McpToolDefinition> = tools.values.sortedBy { it.name }

  fun listToolsJson(): JSONArray {
    val arr = JSONArray()
    listTools().forEach { tool ->
      arr.put(JSONObject().apply {
        put("name", tool.name)
        put("description", tool.description)
        put("inputSchema", tool.inputSchema)
      })
    }
    return arr
  }

  suspend fun invokeTool(name: String, arguments: JSONObject): JSONObject {
    val tool = tools[name]
      ?: throw McpJsonRpcException(McpJsonRpcException.METHOD_NOT_FOUND, "Unknown MCP tool: $name")
    enforceCapabilityPolicy(name)
    return try {
      tool.handler(arguments)
    } catch (e: McpJsonRpcException) {
      throw e
    } catch (e: PathSecurityException) {
      throw McpJsonRpcException(McpJsonRpcException.SECURITY_OR_CONFLICT, e.message ?: "Path security error")
    } catch (e: RevisionConflictException) {
      throw McpJsonRpcException(McpJsonRpcException.SECURITY_OR_CONFLICT, e.message ?: "Revision conflict")
    } catch (e: ApprovalRequiredException) {
      throw McpJsonRpcException(McpJsonRpcException.CAPABILITY_DISABLED, e.message ?: "Approval denied")
    } catch (e: IllegalArgumentException) {
      throw McpJsonRpcException(McpJsonRpcException.INVALID_PARAMS, e.message ?: "Invalid tool parameters")
    } catch (t: Throwable) {
      throw McpJsonRpcException(McpJsonRpcException.INTERNAL_ERROR, t.message ?: t::class.java.simpleName)
    }
  }

  private fun enforceCapabilityPolicy(toolName: String) {
    val policy = securityService.policy.value
    val domain = toolName.substringBefore('.')
    val allowed = when (domain) {
      "python" -> policy.mcpPythonEnabled
      "filesystem" -> policy.mcpFilesystemEnabled
      "model", "inference", "tensor" -> policy.mcpModelEnabled
      "hardware" -> policy.mcpHardwareEnabled
      else -> true
    }
    if (!allowed) {
      throw McpJsonRpcException(
        McpJsonRpcException.CAPABILITY_DISABLED,
        "MCP capability '$domain' is disabled by user security policy",
      )
    }
  }
}
