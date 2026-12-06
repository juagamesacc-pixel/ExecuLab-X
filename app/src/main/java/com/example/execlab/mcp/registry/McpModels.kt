package com.example.execlab.mcp.registry

import org.json.JSONObject

data class McpToolDefinition(
  val name: String,
  val category: String,
  val description: String,
  val inputSchema: JSONObject,
  val handler: suspend (JSONObject) -> JSONObject,
)

data class McpResourceDefinition(
  val uri: String,
  val name: String,
  val description: String,
  val mimeType: String = "application/json",
  val reader: suspend () -> String,
)

data class McpPromptDefinition(
  val name: String,
  val description: String,
  val argumentsSchema: List<Pair<String, String>>,
  val renderer: suspend (JSONObject) -> String,
)

class McpJsonRpcException(
  val code: Int,
  override val message: String,
  val data: JSONObject? = null,
) : RuntimeException(message) {
  companion object {
    const val PARSE_ERROR = -32700
    const val INVALID_REQUEST = -32600
    const val METHOD_NOT_FOUND = -32601
    const val INVALID_PARAMS = -32602
    const val INTERNAL_ERROR = -32603
    const val CAPABILITY_DISABLED = -32001
    const val UNAUTHORIZED = -32002
    const val SECURITY_OR_CONFLICT = -32003
  }
}

fun jsonSchema(
  properties: Map<String, JSONObject>,
  required: List<String> = emptyList(),
): JSONObject = JSONObject().apply {
  put("type", "object")
  val propsObj = JSONObject()
  properties.forEach { (k, v) -> propsObj.put(k, v) }
  put("properties", propsObj)
  if (required.isNotEmpty()) {
    put("required", org.json.JSONArray(required))
  }
  put("additionalProperties", true)
}

fun prop(type: String, description: String): JSONObject = JSONObject().apply {
  put("type", type)
  put("description", description)
}
