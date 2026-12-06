package com.example.execlab.core.events

import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.util.concurrent.atomic.AtomicLong

data class AppEvent(
  val eventId: String = IdGenerator.newId("evt"),
  val sequence: Long,
  val type: EventType,
  val timestampMs: Long = System.currentTimeMillis(),
  val projectId: String? = null,
  val resourceId: String? = null,
  val revision: Long = 0L,
  val source: EventSource,
  val summary: String,
  val payload: Map<String, String> = emptyMap(),
)

data class SyncBadgeState(
  val lastSource: EventSource? = null,
  val label: String = "",
  val timestampMs: Long = 0L,
  val eventType: EventType? = null,
)

class ApplicationEventBus(
  private val onPersistEvent: (suspend (AppEvent) -> Unit)? = null,
) {
  private val seqCounter = AtomicLong(0L)
  private val _events = MutableSharedFlow<AppEvent>(replay = 32, extraBufferCapacity = 256)
  val events: SharedFlow<AppEvent> = _events.asSharedFlow()

  fun currentSequence(): Long = seqCounter.get()

  private val _recentEvents = MutableStateFlow<List<AppEvent>>(emptyList())
  val recentEvents: StateFlow<List<AppEvent>> = _recentEvents.asStateFlow()

  private val _lastExternalSync = MutableStateFlow<SyncBadgeState?>(null)
  val lastExternalSync: StateFlow<SyncBadgeState?> = _lastExternalSync.asStateFlow()

  suspend fun emit(
    type: EventType,
    source: EventSource,
    summary: String,
    projectId: String? = null,
    resourceId: String? = null,
    revision: Long = 0L,
    payload: Map<String, String> = emptyMap(),
  ): AppEvent {
    val event = AppEvent(
      sequence = seqCounter.incrementAndGet(),
      type = type,
      projectId = projectId,
      resourceId = resourceId,
      revision = revision,
      source = source,
      summary = summary,
      payload = payload,
    )
    _recentEvents.update { current -> (listOf(event) + current).take(250) }
    if (source == EventSource.MCP || source == EventSource.PYTHON) {
      val badgeLabel = when (source) {
        EventSource.MCP -> "MCP updated: $summary"
        EventSource.PYTHON -> "Python modified: $summary"
        else -> summary
      }
      _lastExternalSync.value = SyncBadgeState(
        lastSource = source,
        label = badgeLabel,
        timestampMs = event.timestampMs,
        eventType = type,
      )
    }
    _events.emit(event)
    runCatching { onPersistEvent?.invoke(event) }
    return event
  }

  fun clearSyncBadge() {
    _lastExternalSync.value = null
  }
}
