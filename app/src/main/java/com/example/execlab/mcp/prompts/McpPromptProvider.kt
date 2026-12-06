package com.example.execlab.mcp.prompts

import com.example.execlab.mcp.registry.McpJsonRpcException
import com.example.execlab.mcp.registry.McpPromptDefinition
import org.json.JSONArray
import org.json.JSONObject

class McpPromptProvider {
  val prompts: List<McpPromptDefinition> = listOf(
    McpPromptDefinition(
      name = "run_numpy_experiment",
      description = "Write and execute a NumPy numerical experiment in the active project workspace.",
      argumentsSchema = listOf("topic" to "Experiment topic or dataset goal"),
    ) { args ->
      val topic = args.optString("topic", "matrix benchmark")
      "Use `python.execute` to create a structured Python script under `scripts/` for '$topic', compute results with NumPy, save artifacts as `.npy` or `.json`, and record an experiment via `execlab.experiments.save`."
    },
    McpPromptDefinition(
      name = "benchmark_model",
      description = "Inspect a registered Burn model weights artifact or bundle and benchmark compatible backends.",
      argumentsSchema = listOf("model_id" to "Target model ID"),
    ) { args ->
      val mid = args.optString("model_id", "")
      "Call `model.inspect` for '$mid', verify its methods with `model.get_methods`, check `hardware.backends`, and run `hardware.benchmark` across supported Vulkan/XNNPACK backends."
    },
    McpPromptDefinition(
      name = "inspect_workspace",
      description = "Inspect project files, recent events, and active runtime diagnostics.",
      argumentsSchema = emptyList(),
    ) {
      "Read `execlab://projects/tree` and `execlab://app/status`, then inspect key scripts using `filesystem.read`."
    },
  )

  fun listPromptsJson(): JSONArray {
    val arr = JSONArray()
    prompts.forEach { p ->
      arr.put(JSONObject().apply {
        put("name", p.name)
        put("description", p.description)
        put("arguments", JSONArray(p.argumentsSchema.map { (name, desc) ->
          JSONObject().put("name", name).put("description", desc).put("required", false)
        }))
      })
    }
    return arr
  }

  suspend fun getPrompt(name: String, args: JSONObject): JSONObject {
    val prompt = prompts.firstOrNull { it.name == name }
      ?: throw McpJsonRpcException(McpJsonRpcException.METHOD_NOT_FOUND, "Unknown MCP prompt: $name")
    val text = prompt.renderer(args)
    return JSONObject().apply {
      put("description", prompt.description)
      put("messages", JSONArray().put(JSONObject().apply {
        put("role", "user")
        put("content", JSONObject().put("type", "text").put("text", text))
      }))
    }
  }
}
