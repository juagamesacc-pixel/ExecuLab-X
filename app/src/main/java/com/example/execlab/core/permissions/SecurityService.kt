package com.example.execlab.core.permissions

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import com.example.execlab.core.common.TrustLevel
import com.example.execlab.core.events.ApplicationEventBus
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.security.SecureRandom
import java.util.concurrent.ConcurrentHashMap

private val Context.securityDataStore: DataStore<Preferences> by preferencesDataStore(name = "execlab_security")

data class SecurityPolicy(
  val mcpPort: Int = 8765,
  val localhostOnly: Boolean = true,
  val remoteAccessEnabled: Boolean = false,
  val authEnabled: Boolean = true,
  val authToken: String = "",
  val mcpPythonEnabled: Boolean = true,
  val mcpModelEnabled: Boolean = true,
  val mcpFilesystemEnabled: Boolean = true,
  val mcpHardwareEnabled: Boolean = true,
  val mcpNetworkForPythonDefault: Boolean = false,
  val requireApprovalForMcpPython: Boolean = false,
  val secretRedactionEnabled: Boolean = true,
  val defaultPythonTimeoutSec: Int = 30,
  val maxPythonOutputBytes: Int = 262_144,
  val maxRequestSizeBytes: Int = 4_194_304,
)

data class PendingApprovalRequest(
  val id: String,
  val projectId: String,
  val title: String,
  val source: EventSource,
  val trustLevel: TrustLevel,
  val codePreview: String,
  val requestedNetwork: Boolean,
  val createdAtMs: Long = System.currentTimeMillis(),
)

class SecurityService(
  private val context: Context,
  private val eventBus: ApplicationEventBus,
) {
  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

  private val _policy = MutableStateFlow(SecurityPolicy(authToken = generateToken()))
  val policy: StateFlow<SecurityPolicy> = _policy.asStateFlow()

  private val _pendingApprovals = MutableStateFlow<List<PendingApprovalRequest>>(emptyList())
  val pendingApprovals: StateFlow<List<PendingApprovalRequest>> = _pendingApprovals.asStateFlow()

  private val approvalWaiters = ConcurrentHashMap<String, CompletableDeferred<Boolean>>()

  init {
    scope.launch {
      loadFromDataStore()
    }
  }

  private suspend fun loadFromDataStore() {
    val prefs = context.securityDataStore.data.first()
    val savedToken = prefs[KEY_AUTH_TOKEN] ?: generateToken().also { token ->
      context.securityDataStore.edit { it[KEY_AUTH_TOKEN] = token }
    }
    _policy.value = SecurityPolicy(
      mcpPort = prefs[KEY_MCP_PORT] ?: 8765,
      localhostOnly = prefs[KEY_LOCALHOST_ONLY] ?: true,
      remoteAccessEnabled = prefs[KEY_REMOTE_ACCESS] ?: false,
      authEnabled = prefs[KEY_AUTH_ENABLED] ?: true,
      authToken = savedToken,
      mcpPythonEnabled = prefs[KEY_MCP_PYTHON] ?: true,
      mcpModelEnabled = prefs[KEY_MCP_MODEL] ?: true,
      mcpFilesystemEnabled = prefs[KEY_MCP_FS] ?: true,
      mcpHardwareEnabled = prefs[KEY_MCP_HW] ?: true,
      mcpNetworkForPythonDefault = prefs[KEY_MCP_NET] ?: false,
      requireApprovalForMcpPython = prefs[KEY_APPROVAL_MCP_PY] ?: false,
      secretRedactionEnabled = prefs[KEY_REDACT_SECRETS] ?: true,
      defaultPythonTimeoutSec = prefs[KEY_PY_TIMEOUT] ?: 30,
      maxPythonOutputBytes = prefs[KEY_MAX_OUTPUT] ?: 262_144,
    )
  }

  suspend fun updatePolicy(source: EventSource = EventSource.UI, transform: (SecurityPolicy) -> SecurityPolicy) {
    val updated = transform(_policy.value).let { p ->
      if (p.remoteAccessEnabled) p.copy(localhostOnly = false) else p.copy(localhostOnly = true)
    }
    _policy.value = updated
    context.securityDataStore.edit { prefs ->
      prefs[KEY_MCP_PORT] = updated.mcpPort
      prefs[KEY_LOCALHOST_ONLY] = updated.localhostOnly
      prefs[KEY_REMOTE_ACCESS] = updated.remoteAccessEnabled
      prefs[KEY_AUTH_ENABLED] = updated.authEnabled
      prefs[KEY_AUTH_TOKEN] = updated.authToken
      prefs[KEY_MCP_PYTHON] = updated.mcpPythonEnabled
      prefs[KEY_MCP_MODEL] = updated.mcpModelEnabled
      prefs[KEY_MCP_FS] = updated.mcpFilesystemEnabled
      prefs[KEY_MCP_HW] = updated.mcpHardwareEnabled
      prefs[KEY_MCP_NET] = updated.mcpNetworkForPythonDefault
      prefs[KEY_APPROVAL_MCP_PY] = updated.requireApprovalForMcpPython
      prefs[KEY_REDACT_SECRETS] = updated.secretRedactionEnabled
      prefs[KEY_PY_TIMEOUT] = updated.defaultPythonTimeoutSec
      prefs[KEY_MAX_OUTPUT] = updated.maxPythonOutputBytes
    }
    eventBus.emit(
      type = EventType.SECURITY_POLICY_UPDATED,
      source = source,
      summary = "Security policy updated (auth=${updated.authEnabled}, localhostOnly=${updated.localhostOnly})",
      payload = mapOf(
        "authEnabled" to updated.authEnabled.toString(),
        "localhostOnly" to updated.localhostOnly.toString(),
        "mcpPython" to updated.mcpPythonEnabled.toString(),
        "requireApproval" to updated.requireApprovalForMcpPython.toString(),
      ),
    )
  }

  suspend fun rotateAuthToken(): String {
    val next = generateToken()
    updatePolicy(EventSource.UI) { it.copy(authToken = next) }
    return next
  }

  suspend fun requestApprovalAndAwait(
    projectId: String,
    title: String,
    source: EventSource,
    codePreview: String,
    requestedNetwork: Boolean,
  ): Boolean {
    val id = IdGenerator.newId("apr")
    val req = PendingApprovalRequest(
      id = id,
      projectId = projectId,
      title = title,
      source = source,
      trustLevel = TrustLevel.LLM_AWAITING_APPROVAL,
      codePreview = codePreview.take(2000),
      requestedNetwork = requestedNetwork,
    )
    val deferred = CompletableDeferred<Boolean>()
    approvalWaiters[id] = deferred
    _pendingApprovals.update { list -> list + req }
    eventBus.emit(
      type = EventType.SECURITY_APPROVAL_REQUIRED,
      source = source,
      summary = "Approval required: $title",
      projectId = projectId,
      resourceId = id,
    )
    return try {
      deferred.await()
    } finally {
      approvalWaiters.remove(id)
      _pendingApprovals.update { list -> list.filterNot { it.id == id } }
    }
  }

  fun resolveApproval(approvalId: String, approved: Boolean) {
    approvalWaiters[approvalId]?.complete(approved)
    _pendingApprovals.update { list -> list.filterNot { it.id == approvalId } }
  }

  fun redactSecrets(text: String): String {
    val current = _policy.value
    if (!current.secretRedactionEnabled) return text
    var result = text
    if (current.authToken.isNotBlank()) {
      result = result.replace(current.authToken, "[REDACTED_TOKEN]")
    }
    result = result.replace(Regex("(?i)(api[_-]?key|secret|token|password)\\s*[:=]\\s*['\"]?[A-Za-z0-9_\\-]{8,}['\"]?"), "$1=[REDACTED]")
    return result
  }

  private fun generateToken(): String {
    val bytes = ByteArray(24)
    SecureRandom().nextBytes(bytes)
    return "exl_" + bytes.joinToString("") { "%02x".format(it) }
  }

  companion object {
    private val KEY_MCP_PORT = intPreferencesKey("mcp_port")
    private val KEY_LOCALHOST_ONLY = booleanPreferencesKey("localhost_only")
    private val KEY_REMOTE_ACCESS = booleanPreferencesKey("remote_access")
    private val KEY_AUTH_ENABLED = booleanPreferencesKey("auth_enabled")
    private val KEY_AUTH_TOKEN = stringPreferencesKey("auth_token")
    private val KEY_MCP_PYTHON = booleanPreferencesKey("mcp_python")
    private val KEY_MCP_MODEL = booleanPreferencesKey("mcp_model")
    private val KEY_MCP_FS = booleanPreferencesKey("mcp_fs")
    private val KEY_MCP_HW = booleanPreferencesKey("mcp_hw")
    private val KEY_MCP_NET = booleanPreferencesKey("mcp_net")
    private val KEY_APPROVAL_MCP_PY = booleanPreferencesKey("approval_mcp_py")
    private val KEY_REDACT_SECRETS = booleanPreferencesKey("redact_secrets")
    private val KEY_PY_TIMEOUT = intPreferencesKey("py_timeout")
    private val KEY_MAX_OUTPUT = intPreferencesKey("max_output")
  }
}
