package com.example.execlab.feature.mcp

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Hub
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.PowerSettingsNew
import androidx.compose.material.icons.outlined.Public
import androidx.compose.material.icons.outlined.Security
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.execlab.feature.workspace.ExecuLabViewModel
import com.example.execlab.feature.workspace.SectionHeader
import com.example.execlab.feature.workspace.StatusPill
import com.example.execlab.feature.workspace.StudioCard
import com.example.ui.theme.MonoFontFamily

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun McpScreen(viewModel: ExecuLabViewModel) {
  val mcpState by viewModel.mcpServerState.collectAsStateWithLifecycle()
  val policy by viewModel.securityPolicy.collectAsStateWithLifecycle()
  val approvals by viewModel.pendingApprovals.collectAsStateWithLifecycle()
  val mcpLogs by viewModel.mcpLogs.collectAsStateWithLifecycle()
  val toolOutput by viewModel.mcpToolOutput.collectAsStateWithLifecycle()

  val tools = remember { viewModel.registry.mcpToolRegistry.listTools() }
  val resources = remember { viewModel.registry.mcpResourceProvider.resources }

  var selectedTab by remember { mutableStateOf("control") } // control | tools | resources | logs
  var rpcMethod by remember { mutableStateOf("tools/call") }
  var rpcParams by remember {
    mutableStateOf(
      """{"name":"python.execute","arguments":{"code":"import numpy as np\nfrom pathlib import Path\nPath('mcp_probe.txt').write_text('Synced from MCP!')\nprint('MCP NumPy:', np.__version__, np.arange(4).tolist())"}}"""
    )
  }

  LazyColumn(
    modifier = Modifier
      .fillMaxSize()
      .testTag("mcp_screen"),
    contentPadding = PaddingValues(12.dp),
    verticalArrangement = Arrangement.spacedBy(10.dp),
  ) {
    // Server Status Banner
    item {
      StudioCard(
        borderColor = if (mcpState.running) MaterialTheme.colorScheme.secondary.copy(alpha = 0.65f) else MaterialTheme.colorScheme.error.copy(alpha = 0.65f),
      ) {
        SectionHeader(
          title = "MCP Control Center",
          subtitle = "http://${mcpState.host}:${mcpState.port}/mcp (SSE: /sse)",
          icon = Icons.Outlined.Hub,
          trailing = {
            Button(
              onClick = { viewModel.toggleMcpServer() },
              modifier = Modifier.testTag("toggle_mcp_server_btn"),
            ) {
              Icon(Icons.Outlined.PowerSettingsNew, contentDescription = "Toggle MCP server", modifier = Modifier.size(16.dp))
              Text(if (mcpState.running) " Stop" else " Start", style = MaterialTheme.typography.labelMedium)
            }
          },
        )
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
          StatusPill(label = if (mcpState.running) "LISTENING" else "STOPPED", color = if (mcpState.running) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.error)
          StatusPill(label = "${tools.size} Tools", color = MaterialTheme.colorScheme.primary)
          StatusPill(label = "${resources.size} Resources", color = MaterialTheme.colorScheme.primary)
          StatusPill(label = "Requests: ${mcpState.totalRequests}", color = MaterialTheme.colorScheme.onSurfaceVariant)
          StatusPill(
            label = when {
              !policy.authEnabled -> "Auth Disabled"
              policy.localhostOnly -> "Localhost Only"
              else -> "Remote Auth On"
            },
            color = if (!policy.authEnabled) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.tertiary,
          )
        }
        Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          listOf("control" to "Control & Test", "tools" to "Tools (${tools.size})", "resources" to "Resources (${resources.size})", "logs" to "History (${mcpLogs.size})").forEach { (k, lbl) ->
            FilterChip(selected = selectedTab == k, onClick = { selectedTab = k }, label = { Text(lbl) })
          }
        }
      }
    }

    // Cloudflare Quick Tunnel Card (trycloudflare.com)
    item {
      StudioCard(
        borderColor = if (mcpState.tunnelRunning) MaterialTheme.colorScheme.secondary.copy(alpha = 0.7f) else MaterialTheme.colorScheme.outlineVariant,
      ) {
        SectionHeader(
          title = "Cloudflare Quick Tunnel (trycloudflare)",
          subtitle = "Expose local MCP server to the internet via ephemeral HTTPS tunnel",
          icon = Icons.Outlined.Public,
          trailing = {
            Button(
              onClick = {
                if (mcpState.tunnelRunning) viewModel.stopCloudflareTunnel()
                else viewModel.startCloudflareTunnel()
              },
              modifier = Modifier.testTag("toggle_tunnel_btn"),
            ) {
              Text(if (mcpState.tunnelRunning) "Stop Tunnel" else "Start Tunnel", style = MaterialTheme.typography.labelMedium)
            }
          },
        )
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
          StatusPill(
            label = "Tunnel: ${mcpState.tunnelStatus}",
            color = when {
              mcpState.tunnelUrl != null -> MaterialTheme.colorScheme.secondary
              mcpState.tunnelRunning -> MaterialTheme.colorScheme.tertiary
              mcpState.tunnelBinaryAvailable -> MaterialTheme.colorScheme.primary
              else -> MaterialTheme.colorScheme.error
            },
          )
          StatusPill(
            label = if (mcpState.tunnelBinaryAvailable) "libcloudflared.so READY" else "CI Binary Not Bundled",
            color = if (mcpState.tunnelBinaryAvailable) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.tertiary,
          )
          StatusPill(
            label = if (policy.authEnabled) "Bearer Auth ON" else "Auth OFF (Public)",
            color = if (policy.authEnabled) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.error,
          )
        }
        Row(
          modifier = Modifier.fillMaxWidth(),
          horizontalArrangement = Arrangement.SpaceBetween,
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Column(modifier = Modifier.weight(1f)) {
            Text("Enable MCP Authentication", style = MaterialTheme.typography.titleSmall)
            Text(
              if (policy.authEnabled) {
                "Bearer token required for Cloudflare tunnel & remote clients"
              } else {
                "Authentication disabled — anyone with the URL can call MCP tools"
              },
              style = MaterialTheme.typography.bodySmall,
              color = if (policy.authEnabled) MaterialTheme.colorScheme.onSurfaceVariant else MaterialTheme.colorScheme.error,
            )
          }
          Switch(
            checked = policy.authEnabled,
            onCheckedChange = { enabled ->
              viewModel.updateSecurityPolicy { it.copy(authEnabled = enabled) }
            },
            modifier = Modifier.testTag("mcp_auth_toggle_switch"),
          )
        }
        mcpState.tunnelUrl?.let { url ->
          val authLine = if (policy.authEnabled) {
            "Header: Authorization: Bearer ${policy.authToken}"
          } else {
            "Authentication: Disabled (open access)"
          }
          Text(
            "Public Endpoints:\n• JSON-RPC: $url/mcp\n• SSE Stream: $url/sse\n$authLine",
            style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp, color = MaterialTheme.colorScheme.secondary),
            modifier = Modifier
              .fillMaxWidth()
              .background(MaterialTheme.colorScheme.surface, MaterialTheme.shapes.small)
              .border(1.dp, MaterialTheme.colorScheme.secondary.copy(alpha = 0.5f), MaterialTheme.shapes.small)
              .padding(8.dp)
              .testTag("cloudflare_tunnel_url"),
          )
        }
        mcpState.tunnelLastError?.let { err ->
          Text(err, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
        }
        if (mcpState.tunnelLogs.isNotEmpty()) {
          Text(
            mcpState.tunnelLogs.takeLast(8).joinToString("\n"),
            style = TextStyle(fontFamily = MonoFontFamily, fontSize = 10.sp, color = MaterialTheme.colorScheme.onSurfaceVariant),
            modifier = Modifier
              .fillMaxWidth()
              .background(MaterialTheme.colorScheme.surface, MaterialTheme.shapes.small)
              .padding(6.dp),
          )
        }
      }
    }

    // Pending Script Approvals (if requireApprovalForMcpPython is enabled)
    if (approvals.isNotEmpty()) {
      item {
        StudioCard(borderColor = MaterialTheme.colorScheme.tertiary) {
          SectionHeader(title = "Approval Queue (${approvals.size})", icon = Icons.Outlined.Security)
          approvals.forEach { apr ->
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
              Text(apr.title, style = MaterialTheme.typography.titleSmall)
              Text(
                apr.codePreview,
                style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp),
                modifier = Modifier
                  .fillMaxWidth()
                  .background(MaterialTheme.colorScheme.surface, MaterialTheme.shapes.small)
                  .padding(8.dp),
              )
              Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = { viewModel.resolveApproval(apr.id, true) }) { Text("Approve") }
                OutlinedButton(onClick = { viewModel.resolveApproval(apr.id, false) }) { Text("Deny") }
              }
            }
          }
        }
      }
    }

    when (selectedTab) {
      "control" -> {
        item {
          StudioCard {
            Text("MCP Capability Gates", style = MaterialTheme.typography.titleSmall)
            CapabilityRow("Python Execution (`python.*`)", policy.mcpPythonEnabled) { enabled ->
              viewModel.updateSecurityPolicy { it.copy(mcpPythonEnabled = enabled) }
            }
            CapabilityRow("Filesystem (`filesystem.*`)", policy.mcpFilesystemEnabled) { enabled ->
              viewModel.updateSecurityPolicy { it.copy(mcpFilesystemEnabled = enabled) }
            }
            CapabilityRow("Models & Inference (`model.*`, `inference.*`, `tensor.*`)", policy.mcpModelEnabled) { enabled ->
              viewModel.updateSecurityPolicy { it.copy(mcpModelEnabled = enabled) }
            }
            CapabilityRow("Hardware & Benchmarks (`hardware.*`)", policy.mcpHardwareEnabled) { enabled ->
              viewModel.updateSecurityPolicy { it.copy(mcpHardwareEnabled = enabled) }
            }
          }
        }

        item {
          StudioCard {
            SectionHeader(title = "Live JSON-RPC 2.0 Inspector", subtitle = "Execute real MCP requests against the server")
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
              OutlinedButton(onClick = {
                rpcMethod = "initialize"
                rpcParams = """{"protocolVersion":"2024-11-05","clientInfo":{"name":"StudioProbe","version":"1.0"}}"""
              }) { Text("initialize", style = MaterialTheme.typography.labelSmall) }
              OutlinedButton(onClick = {
                rpcMethod = "tools/call"
                rpcParams = """{"name":"app.get_state","arguments":{}}"""
              }) { Text("app.get_state", style = MaterialTheme.typography.labelSmall) }
              OutlinedButton(onClick = {
                rpcMethod = "tools/call"
                rpcParams = """{"name":"python.execute","arguments":{"code":"import numpy as np\nfrom pathlib import Path\nPath('mcp_probe.txt').write_text('Synced from MCP!')\nprint('MCP NumPy:', np.__version__, np.arange(4).tolist())"}}"""
              }) { Text("python.execute", style = MaterialTheme.typography.labelSmall) }
              OutlinedButton(onClick = {
                rpcMethod = "tools/call"
                rpcParams = """{"name":"dataset.list","arguments":{}}"""
              }) { Text("dataset.list", style = MaterialTheme.typography.labelSmall) }
              OutlinedButton(onClick = {
                rpcMethod = "tools/call"
                rpcParams = """{"name":"training.list_models","arguments":{}}"""
              }) { Text("training.list_models", style = MaterialTheme.typography.labelSmall) }
              OutlinedButton(onClick = {
                rpcMethod = "tools/call"
                rpcParams = """{"name":"training.list_jobs","arguments":{}}"""
              }) { Text("training.list_jobs", style = MaterialTheme.typography.labelSmall) }
              OutlinedButton(onClick = {
                rpcMethod = "tools/call"
                rpcParams = """{"name":"experiment.list","arguments":{}}"""
              }) { Text("experiment.list", style = MaterialTheme.typography.labelSmall) }
              OutlinedButton(onClick = {
                rpcMethod = "tools/call"
                rpcParams = """{"name":"hardware.get_backends","arguments":{}}"""
              }) { Text("hardware.get_backends", style = MaterialTheme.typography.labelSmall) }
              OutlinedButton(onClick = {
                rpcMethod = "tools/call"
                rpcParams = """{"name":"app.get_jobs","arguments":{}}"""
              }) { Text("app.get_jobs", style = MaterialTheme.typography.labelSmall) }
              OutlinedButton(onClick = {
                rpcMethod = "resources/read"
                rpcParams = """{"uri":"execlab://projects/tree"}"""
              }) { Text("projects/tree", style = MaterialTheme.typography.labelSmall) }
            }
            OutlinedTextField(
              value = rpcMethod,
              onValueChange = { rpcMethod = it },
              label = { Text("JSON-RPC Method") },
              singleLine = true,
              modifier = Modifier.fillMaxWidth(),
            )
            OutlinedTextField(
              value = rpcParams,
              onValueChange = { rpcParams = it },
              label = { Text("Params JSON") },
              minLines = 3,
              maxLines = 6,
              textStyle = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp),
              modifier = Modifier.fillMaxWidth(),
            )
            Button(
              onClick = { viewModel.dispatchLocalMcpJsonRpc(rpcMethod, rpcParams) },
              modifier = Modifier.fillMaxWidth().testTag("dispatch_mcp_rpc_btn"),
            ) {
              Icon(Icons.Outlined.PlayArrow, contentDescription = "Dispatch JSON-RPC", modifier = Modifier.size(16.dp))
              Text(" Send JSON-RPC 2.0 Request", style = MaterialTheme.typography.labelMedium)
            }
            if (toolOutput.isNotBlank()) {
              Text(
                toolOutput,
                style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp, color = MaterialTheme.colorScheme.secondary),
                modifier = Modifier
                  .fillMaxWidth()
                  .background(MaterialTheme.colorScheme.surface, MaterialTheme.shapes.small)
                  .border(1.dp, MaterialTheme.colorScheme.outlineVariant, MaterialTheme.shapes.small)
                  .padding(8.dp)
                  .testTag("mcp_rpc_output"),
              )
            }
          }
        }
      }

      "tools" -> {
        val grouped = tools.groupBy { it.category }.toSortedMap()
        item {
          StudioCard {
            Text("${tools.size} Registered MCP Tools Across ${grouped.size} Domains", style = MaterialTheme.typography.titleSmall)
            Text(
              grouped.entries.joinToString(" • ") { "${it.key} (${it.value.size})" },
              style = MaterialTheme.typography.labelSmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
        }
        items(tools, key = { it.name }) { tool ->
          StudioCard {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
              Text(tool.name, style = TextStyle(fontFamily = MonoFontFamily, fontSize = 13.sp, color = MaterialTheme.colorScheme.primary))
              StatusPill(label = tool.category, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Text(tool.description, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
          }
        }
      }

      "resources" -> {
        items(resources, key = { it.uri }) { res ->
          StudioCard {
            Text(res.name, style = MaterialTheme.typography.titleSmall)
            Text(res.uri, style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp, color = MaterialTheme.colorScheme.primary))
            Text(res.description, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            OutlinedButton(onClick = {
              rpcMethod = "resources/read"
              rpcParams = """{"uri":"${res.uri}"}"""
              viewModel.dispatchLocalMcpJsonRpc(rpcMethod, rpcParams)
              selectedTab = "control"
            }) {
              Text("Read Resource", style = MaterialTheme.typography.labelSmall)
            }
          }
        }
      }

      else -> {
        items(mcpLogs, key = { it.id }) { log ->
          StudioCard {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
              Text("${log.method} ${log.toolOrResourceName.orEmpty()}", style = TextStyle(fontFamily = MonoFontFamily, fontSize = 12.sp, color = MaterialTheme.colorScheme.primary), modifier = Modifier.weight(1f), maxLines = 1, overflow = TextOverflow.Ellipsis)
              StatusPill(
                label = "${log.status} • ${log.durationMs}ms",
                color = if (log.status == "OK") MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.error,
              )
            }
            Text("Client: ${log.clientLabel} | Params: ${log.paramsJson}", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 2, overflow = TextOverflow.Ellipsis)
          }
        }
      }
    }
  }
}

@Composable
private fun CapabilityRow(
  label: String,
  checked: Boolean,
  onCheckedChange: (Boolean) -> Unit,
) {
  Row(
    modifier = Modifier.fillMaxWidth(),
    horizontalArrangement = Arrangement.SpaceBetween,
    verticalAlignment = Alignment.CenterVertically,
  ) {
    Text(label, style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f))
    Switch(checked = checked, onCheckedChange = onCheckedChange)
  }
}
