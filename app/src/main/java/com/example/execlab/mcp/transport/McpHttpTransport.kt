package com.example.execlab.mcp.transport

import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.permissions.SecurityService
import com.example.execlab.data.repositories.AppStateRepository
import com.example.execlab.mcp.server.McpServer
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.OutputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketException
import java.util.Collections
import java.util.concurrent.atomic.AtomicInteger

/**
 * Embedded HTTP + JSON-RPC 2.0 + live SSE transport bound to 127.0.0.1 by default.
 * Remote access on 0.0.0.0 is strictly opt-in and enforces Bearer token authentication.
 */
class McpHttpTransport(
  private val mcpServer: McpServer,
  private val securityService: SecurityService,
  private val stateRepository: AppStateRepository,
  private val eventBus: ApplicationEventBus,
  private val tunnelActiveProvider: () -> Boolean = { false },
) {
  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private var acceptJob: Job? = null
  private var serverSocket: ServerSocket? = null
  private val activeClients = AtomicInteger(0)
  private val openSockets: MutableSet<Socket> = Collections.synchronizedSet(mutableSetOf())

  suspend fun start() {
    if (serverSocket != null && !serverSocket!!.isClosed) return
    val policy = securityService.policy.value
    val bindHost = if (policy.remoteAccessEnabled && !policy.localhostOnly) "0.0.0.0" else "127.0.0.1"
    val bindAddr = InetAddress.getByName(bindHost)
    try {
      val sock = ServerSocket(policy.mcpPort, 32, bindAddr)
      serverSocket = sock
      stateRepository.updateMcpServerState {
        it.copy(running = true, host = bindHost, port = sock.localPort, lastError = null)
      }
      eventBus.emit(
        type = EventType.MCP_SERVER_STATUS_CHANGED,
        source = EventSource.SYSTEM,
        summary = "MCP server listening on http://$bindHost:${sock.localPort}/mcp",
      )
      acceptJob = scope.launch {
        while (isActive && !sock.isClosed) {
          try {
            val client = sock.accept()
            openSockets.add(client)
            launch { handleClient(client) }
          } catch (_: SocketException) {
            break
          } catch (t: Throwable) {
            stateRepository.updateMcpServerState { it.copy(lastError = t.message) }
          }
        }
      }
    } catch (t: Throwable) {
      stateRepository.updateMcpServerState { it.copy(running = false, lastError = t.message) }
    }
  }

  suspend fun stop() {
    runCatching { serverSocket?.close() }
    serverSocket = null
    acceptJob?.cancel()
    acceptJob = null
    synchronized(openSockets) {
      openSockets.forEach { runCatching { it.close() } }
      openSockets.clear()
    }
    stateRepository.updateMcpServerState { it.copy(running = false, connectedClients = 0) }
    eventBus.emit(
      type = EventType.MCP_SERVER_STATUS_CHANGED,
      source = EventSource.SYSTEM,
      summary = "MCP server stopped",
    )
  }

  suspend fun restart() {
    stop()
    start()
  }

  private suspend fun handleClient(socket: Socket) {
    val count = activeClients.incrementAndGet()
    stateRepository.updateMcpServerState { it.copy(connectedClients = count) }
    try {
      socket.soTimeout = 30_000
      val input = BufferedInputStream(socket.getInputStream())
      val output = socket.getOutputStream()

      val headerBytes = ByteArrayOutputStream()
      var prev4 = 0
      while (headerBytes.size() < 16384) {
        val b = input.read()
        if (b == -1) break
        headerBytes.write(b)
        prev4 = (prev4 shl 8) or (b and 0xFF)
        if (prev4 == 0x0D0A0D0A) break
      }
      val headerText = headerBytes.toString(Charsets.UTF_8.name())
      val lines = headerText.split("\r\n").filter { it.isNotEmpty() }
      if (lines.isEmpty()) return

      val requestLine = lines.first().split(" ")
      val httpMethod = requestLine.getOrNull(0) ?: "GET"
      val rawTarget = requestLine.getOrNull(1) ?: "/"
      val path = rawTarget.substringBefore('?')
      val query = rawTarget.substringAfter('?', "")
      val headers = mutableMapOf<String, String>()
      for (line in lines.drop(1)) {
        val idx = line.indexOf(':')
        if (idx > 0) {
          headers[line.substring(0, idx).trim().lowercase()] = line.substring(idx + 1).trim()
        }
      }

      val contentLength = headers["content-length"]?.toIntOrNull()?.coerceIn(0, 4_194_304) ?: 0
      val bodyBytes = ByteArray(contentLength)
      var readTotal = 0
      while (readTotal < contentLength) {
        val n = input.read(bodyBytes, readTotal, contentLength - readTotal)
        if (n <= 0) break
        readTotal += n
      }
      val body = String(bodyBytes, 0, readTotal, Charsets.UTF_8)

      val policy = securityService.policy.value
      val authHeader = headers["authorization"]
      val bearer = authHeader?.removePrefix("Bearer ")?.trim()
      val isRemoteAddress = !socket.inetAddress.isLoopbackAddress
      val isTunnelForwarded = tunnelActiveProvider() ||
        headers.containsKey("cf-connecting-ip") ||
        headers.containsKey("cf-ray") ||
        headers.containsKey("x-forwarded-for")
      val requireAuth = policy.authEnabled && (policy.remoteAccessEnabled || isRemoteAddress || isTunnelForwarded)

      when {
        httpMethod == "OPTIONS" -> {
          writeHttpResponse(output, 204, "text/plain", "")
        }
        path == "/health" -> {
          val status = JSONObject().put("status", "ok").put("server", "ExecuLab X MCP").toString()
          writeHttpResponse(output, 200, "application/json", status)
        }
        path == "/mcp" && httpMethod == "POST" -> {
          val unauthorized = requireAuth && bearer != policy.authToken
          val resp = mcpServer.handleJsonRpc(
            rawBody = body,
            clientLabel = socket.inetAddress.hostAddress ?: "localhost",
            bearerToken = bearer,
            requireAuth = requireAuth,
          )
          when {
            unauthorized -> writeHttpResponse(output, 401, "application/json", resp)
            resp.isEmpty() -> writeHttpResponse(output, 202, "application/json", "")
            else -> writeHttpResponse(output, 200, "application/json", resp)
          }
        }
        path == "/sse" && httpMethod == "GET" -> {
          if (requireAuth && bearer != policy.authToken) {
            writeHttpResponse(output, 401, "application/json", "{\"error\":\"Unauthorized\"}")
            return
          }
          socket.soTimeout = 0
          val minSeq = eventBus.currentSequence()
          val subscribed = kotlinx.coroutines.CompletableDeferred<Unit>()
          val collectorJob = scope.launch {
            try {
              subscribed.complete(Unit)
              eventBus.events.collect { ev ->
                if (ev.sequence <= minSeq) return@collect
                if (socket.isClosed) return@collect
                val payload = JSONObject().apply {
                  put("jsonrpc", "2.0")
                  put("method", "notifications/event")
                  put(
                    "params",
                    JSONObject().apply {
                      put("event_id", ev.eventId)
                      put("sequence", ev.sequence)
                      put("type", ev.type.name)
                      put("source", ev.source.wireName)
                      put("summary", ev.summary)
                      put("project_id", ev.projectId ?: JSONObject.NULL)
                      put("resource_id", ev.resourceId ?: JSONObject.NULL)
                      put("timestamp_ms", ev.timestampMs)
                    },
                  )
                }.toString()
                val frame = "event: notification\ndata: $payload\n\n"
                synchronized(output) {
                  output.write(frame.toByteArray(Charsets.UTF_8))
                  output.flush()
                }
              }
            } catch (_: Throwable) {
              // Client disconnected cleanly
            }
          }
          subscribed.await()

          val hdr = "HTTP/1.1 200 OK\r\n" +
            "Content-Type: text/event-stream; charset=utf-8\r\n" +
            "Cache-Control: no-cache\r\n" +
            "Access-Control-Allow-Origin: *\r\n" +
            "Connection: keep-alive\r\n\r\n" +
            "event: endpoint\ndata: /mcp\n\n"
          synchronized(output) {
            output.write(hdr.toByteArray(Charsets.UTF_8))
            output.flush()
          }

          if (query.contains("oneshot=1")) {
            collectorJob.cancel()
            return
          }

          try {
            while (!socket.isClosed && collectorJob.isActive && serverSocket?.isClosed == false) {
              withTimeoutOrNull(15_000L) {
                collectorJob.join()
              }
              if (collectorJob.isActive && !socket.isClosed) {
                synchronized(output) {
                  output.write(": keepalive\n\n".toByteArray(Charsets.UTF_8))
                  output.flush()
                }
              }
            }
          } finally {
            collectorJob.cancel()
          }
        }
        else -> {
          writeHttpResponse(output, 404, "application/json", "{\"error\":\"Not found\"}")
        }
      }
    } catch (_: Throwable) {
      // Connection closed cleanly
    } finally {
      openSockets.remove(socket)
      runCatching { socket.close() }
      val next = activeClients.decrementAndGet().coerceAtLeast(0)
      stateRepository.updateMcpServerState { it.copy(connectedClients = next) }
    }
  }

  private fun writeHttpResponse(out: OutputStream, statusCode: Int, contentType: String, body: String) {
    val bodyBytes = body.toByteArray(Charsets.UTF_8)
    val reason = when (statusCode) {
      200 -> "OK"
      202 -> "Accepted"
      204 -> "No Content"
      401 -> "Unauthorized"
      404 -> "Not Found"
      else -> "OK"
    }
    val headers = buildString {
      append("HTTP/1.1 $statusCode $reason\r\n")
      append("Content-Type: $contentType; charset=utf-8\r\n")
      append("Content-Length: ${bodyBytes.size}\r\n")
      append("Access-Control-Allow-Origin: *\r\n")
      append("Access-Control-Allow-Headers: Content-Type, Authorization\r\n")
      append("Connection: close\r\n\r\n")
    }
    out.write(headers.toByteArray(Charsets.UTF_8))
    if (bodyBytes.isNotEmpty()) out.write(bodyBytes)
    out.flush()
  }
}
