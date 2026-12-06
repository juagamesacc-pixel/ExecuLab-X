package com.example.execlab.mcp.server

import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import com.example.execlab.core.database.McpRequestLogDao
import com.example.execlab.core.database.McpRequestLogEntity
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.permissions.SecurityService
import com.example.execlab.data.repositories.AppStateRepository
import com.example.execlab.mcp.prompts.McpPromptProvider
import com.example.execlab.mcp.registry.McpJsonRpcException
import com.example.execlab.mcp.registry.McpToolRegistry
import com.example.execlab.mcp.resources.McpResourceProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

class McpServer(
  val toolRegistry: McpToolRegistry,
  val resourceProvider: McpResourceProvider,
  val promptProvider: McpPromptProvider,
  private val mcpRequestLogDao: McpRequestLogDao,
  private val securityService: SecurityService,
  private val stateRepository: AppStateRepository,
  private val eventBus: ApplicationEventBus,
) {
  suspend fun handleJsonRpc(
    rawBody: String,
    clientLabel: String = "localhost-client",
    bearerToken: String? = null,
    requireAuth: Boolean = false,
  ): String = withContext(Dispatchers.IO) {
    val t0 = System.currentTimeMillis()
    val policy = securityService.policy.value
    if (rawBody.toByteArray().size > policy.maxRequestSizeBytes) {
      return@withContext errorResponse(JSONObject.NULL, McpJsonRpcException.INVALID_REQUEST, "Request exceeds size limit")
    }

    if (requireAuth && bearerToken != policy.authToken) {
      return@withContext errorResponse(JSONObject.NULL, McpJsonRpcException.UNAUTHORIZED, "Invalid or missing MCP bearer token")
    }

    val requestObj = try {
      JSONObject(rawBody)
    } catch (_: Throwable) {
      return@withContext errorResponse(JSONObject.NULL, McpJsonRpcException.PARSE_ERROR, "Invalid JSON-RPC payload")
    }

    val id: Any = if (requestObj.has("id")) requestObj.get("id") else JSONObject.NULL
    val method = requestObj.optString("method", "")
    if (method.isBlank()) {
      return@withContext errorResponse(id, McpJsonRpcException.INVALID_REQUEST, "Missing JSON-RPC 'method'")
    }
    val params = requestObj.optJSONObject("params") ?: JSONObject()

    var toolOrResource: String? = null
    var errorCode: Int? = null
    var errorMessage: String? = null

    val responseJson = try {
      val resultObj = when (method) {
        "initialize" -> JSONObject().apply {
          put("protocolVersion", "2024-11-05")
          put("capabilities", JSONObject().apply {
            put("tools", JSONObject().put("listChanged", true))
            put("resources", JSONObject().put("subscribe", true).put("listChanged", true))
            put("prompts", JSONObject().put("listChanged", true))
          })
          put("serverInfo", JSONObject().apply {
            put("name", "ExecuLab X MCP")
            put("version", "1.0.0")
          })
        }
        "notifications/initialized", "notifications/cancelled" -> {
          return@withContext "" // JSON-RPC notifications have no response
        }
        "ping" -> JSONObject()
        "tools/list" -> JSONObject().put("tools", toolRegistry.listToolsJson())
        "tools/call" -> {
          val toolName = params.optString("name", "")
          toolOrResource = toolName
          val arguments = params.optJSONObject("arguments") ?: JSONObject()
          val structured = toolRegistry.invokeTool(toolName, arguments)
          val redactedText = securityService.redactSecrets(structured.toString(2))
          JSONObject().apply {
            put("content", JSONArray().put(JSONObject().put("type", "text").put("text", redactedText)))
            put("structuredContent", JSONObject(redactedText))
            put("isError", false)
          }
        }
        "resources/list" -> JSONObject().put("resources", resourceProvider.listResourcesJson())
        "resources/read" -> {
          val uri = params.optString("uri", "")
          toolOrResource = uri
          val (mime, content) = resourceProvider.readResource(uri)
          JSONObject().put("contents", JSONArray().put(JSONObject().apply {
            put("uri", uri)
            put("mimeType", mime)
            put("text", securityService.redactSecrets(content))
          }))
        }
        "prompts/list" -> JSONObject().put("prompts", promptProvider.listPromptsJson())
        "prompts/get" -> {
          val pName = params.optString("name", "")
          toolOrResource = pName
          promptProvider.getPrompt(pName, params.optJSONObject("arguments") ?: JSONObject())
        }
        else -> throw McpJsonRpcException(McpJsonRpcException.METHOD_NOT_FOUND, "Unsupported MCP method: $method")
      }
      JSONObject().apply {
        put("jsonrpc", "2.0")
        put("id", id)
        put("result", resultObj)
      }.toString()
    } catch (e: McpJsonRpcException) {
      errorCode = e.code
      errorMessage = e.message
      errorResponse(id, e.code, e.message)
    } catch (t: Throwable) {
      errorCode = McpJsonRpcException.INTERNAL_ERROR
      errorMessage = t.message ?: t::class.java.simpleName
      errorResponse(id, McpJsonRpcException.INTERNAL_ERROR, errorMessage)
    }

    val duration = System.currentTimeMillis() - t0
    mcpRequestLogDao.insert(
      McpRequestLogEntity(
        id = IdGenerator.newId("mcpreq"),
        jsonRpcId = id.takeIf { it != JSONObject.NULL }?.toString(),
        method = method,
        toolOrResourceName = toolOrResource,
        paramsJson = securityService.redactSecrets(params.toString().take(1000)),
        status = if (errorCode == null) "OK" else "ERROR",
        durationMs = duration,
        clientLabel = clientLabel,
        errorCode = errorCode,
        errorMessage = errorMessage,
        timestampMs = System.currentTimeMillis(),
      )
    )
    stateRepository.updateMcpServerState { it.copy(totalRequests = it.totalRequests + 1L) }
    eventBus.emit(
      type = EventType.MCP_REQUEST_RECEIVED,
      source = EventSource.MCP,
      summary = "$method ${toolOrResource.orEmpty()} (${if (errorCode == null) "OK" else "ERR $errorCode"})",
      payload = mapOf("method" to method, "durationMs" to duration.toString()),
    )
    responseJson
  }

  private fun errorResponse(id: Any, code: Int, message: String): String =
    JSONObject().apply {
      put("jsonrpc", "2.0")
      put("id", id)
      put("error", JSONObject().apply {
        put("code", code)
        put("message", message)
      })
    }.toString()
}
