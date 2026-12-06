package com.example.execlab.mcp.tunnel

import android.content.Context
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.data.repositories.AppStateRepository
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.util.concurrent.TimeUnit

// Manages the bundled `libcloudflared.so` trycloudflare quick-tunnel executable so the
// localhost MCP server can be securely exposed via an ephemeral `trycloudflare.com` URL.
class CloudflareTunnelService(
  private val context: Context,
  private val stateRepository: AppStateRepository,
  private val eventBus: ApplicationEventBus,
) {
  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private val mutex = Mutex()
  private val urlRegex = Regex("""https://[a-zA-Z0-9-]+\.trycloudflare\.com""")

  @Volatile
  private var process: Process? = null
  private var readerJob: Job? = null
  private val logLines = ArrayDeque<String>(80)

  fun binaryFile(): File = File(context.applicationInfo.nativeLibraryDir, "libcloudflared.so")

  fun isBinaryAvailable(): Boolean {
    val f = binaryFile()
    return f.exists() && f.canExecute()
  }

  fun isRunning(): Boolean = process?.isAlive == true

  suspend fun refreshAvailability() {
    val available = isBinaryAvailable()
    stateRepository.updateMcpServerState { st ->
      st.copy(
        tunnelBinaryAvailable = available,
        tunnelStatus = when {
          isRunning() -> st.tunnelStatus
          available -> "READY"
          else -> "BINARY_NOT_BUNDLED"
        },
      )
    }
  }

  suspend fun startQuickTunnel(localPort: Int) = mutex.withLock {
    val available = isBinaryAvailable()
    if (!available) {
      val msg = "libcloudflared.so is not present in nativeLibraryDir (${binaryFile().absolutePath}). Build via the GitHub Actions arm64-v8a workflow to bundle trycloudflare."
      stateRepository.updateMcpServerState {
        it.copy(
          tunnelBinaryAvailable = false,
          tunnelRunning = false,
          tunnelStatus = "UNAVAILABLE",
          tunnelLastError = msg,
        )
      }
      eventBus.emit(
        type = EventType.TUNNEL_STATUS_CHANGED,
        source = EventSource.SYSTEM,
        summary = "Cloudflare tunnel binary not bundled in local build",
      )
      return@withLock
    }

    if (isRunning()) return@withLock

    stopProcessInternal()
    logLines.clear()
    appendLog("Starting cloudflared quick tunnel -> http://127.0.0.1:$localPort")

    stateRepository.updateMcpServerState {
      it.copy(
        tunnelBinaryAvailable = true,
        tunnelRunning = true,
        tunnelUrl = null,
        tunnelStatus = "CONNECTING",
        tunnelLastError = null,
        tunnelLogs = logLines.toList(),
      )
    }

    try {
      val tmpDir = File(context.cacheDir, "cloudflared_tmp").apply { mkdirs() }
      val pb = ProcessBuilder(
        binaryFile().absolutePath,
        "tunnel",
        "--url",
        "http://127.0.0.1:$localPort",
        "--protocol",
        "http2",
        "--no-autoupdate",
      ).apply {
        redirectErrorStream(true)
        directory(tmpDir)
        environment()["HOME"] = tmpDir.absolutePath
        environment()["TMPDIR"] = tmpDir.absolutePath
      }

      val proc = pb.start()
      process = proc

      eventBus.emit(
        type = EventType.TUNNEL_STATUS_CHANGED,
        source = EventSource.UI,
        summary = "Connecting trycloudflare tunnel to 127.0.0.1:$localPort",
      )

      readerJob = scope.launch {
        try {
          BufferedReader(InputStreamReader(proc.inputStream)).use { reader ->
            var line: String? = reader.readLine()
            while (isActive && line != null) {
              appendLog(line)
              val match = urlRegex.find(line)?.value
              if (match != null) {
                stateRepository.updateMcpServerState {
                  it.copy(
                    tunnelRunning = true,
                    tunnelUrl = match,
                    tunnelStatus = "ONLINE",
                    tunnelLastError = null,
                    tunnelLogs = logLines.toList(),
                  )
                }
                eventBus.emit(
                  type = EventType.TUNNEL_STATUS_CHANGED,
                  source = EventSource.SYSTEM,
                  summary = "Cloudflare tunnel live: $match/mcp",
                  payload = mapOf("url" to match),
                )
              } else {
                stateRepository.updateMcpServerState {
                  it.copy(tunnelLogs = logLines.toList())
                }
              }
              line = reader.readLine()
            }
          }
        } catch (t: Throwable) {
          appendLog("Tunnel stream closed: ${t.message}")
        } finally {
          val exitCode = runCatching { proc.waitFor() }.getOrNull()
          val wasStoppedExplicitly = process !== proc
          if (!wasStoppedExplicitly) {
            process = null
            stateRepository.updateMcpServerState {
              it.copy(
                tunnelRunning = false,
                tunnelUrl = null,
                tunnelStatus = "STOPPED",
                tunnelLastError = if (exitCode != null && exitCode != 0) "cloudflared exited with code $exitCode" else it.tunnelLastError,
                tunnelLogs = logLines.toList(),
              )
            }
            eventBus.emit(
              type = EventType.TUNNEL_STATUS_CHANGED,
              source = EventSource.SYSTEM,
              summary = "Cloudflare tunnel exited (code=$exitCode)",
            )
          }
        }
      }
    } catch (t: Throwable) {
      process = null
      appendLog("Failed to spawn cloudflared: ${t.message}")
      stateRepository.updateMcpServerState {
        it.copy(
          tunnelRunning = false,
          tunnelUrl = null,
          tunnelStatus = "ERROR",
          tunnelLastError = t.message ?: "Failed to launch libcloudflared.so",
          tunnelLogs = logLines.toList(),
        )
      }
    }
  }

  suspend fun stopTunnel() = mutex.withLock {
    stopProcessInternal()
    appendLog("Tunnel stopped by user")
    stateRepository.updateMcpServerState {
      it.copy(
        tunnelRunning = false,
        tunnelUrl = null,
        tunnelStatus = if (isBinaryAvailable()) "READY" else "BINARY_NOT_BUNDLED",
        tunnelLogs = logLines.toList(),
      )
    }
    eventBus.emit(
      type = EventType.TUNNEL_STATUS_CHANGED,
      source = EventSource.UI,
      summary = "Cloudflare tunnel stopped",
    )
  }

  private fun stopProcessInternal() {
    val current = process
    process = null
    readerJob?.cancel()
    readerJob = null
    if (current != null) {
      runCatching {
        current.destroy()
        if (!current.waitFor(500, TimeUnit.MILLISECONDS)) {
          current.destroyForcibly()
        }
      }
    }
  }

  private fun appendLog(line: String) {
    synchronized(logLines) {
      if (logLines.size >= 80) logLines.removeFirst()
      logLines.addLast(line)
    }
  }
}
