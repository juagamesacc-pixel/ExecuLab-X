package com.example.execlab.runtime

import android.content.Context
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.preferencesDataStore
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.events.ApplicationEventBus
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch

private val Context.runtimePrefsDataStore by preferencesDataStore(name = "execlab_runtime_prefs")

class RuntimePreferences(
  private val context: Context,
  private val eventBus: ApplicationEventBus,
) {
  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private val keyVulkanEnabled = booleanPreferencesKey("vulkan_enabled")

  private val _vulkanEnabled = MutableStateFlow(true)
  val vulkanEnabled: StateFlow<Boolean> = _vulkanEnabled.asStateFlow()

  init {
    scope.launch {
      runCatching {
        val prefs = context.runtimePrefsDataStore.data.first()
        _vulkanEnabled.value = prefs[keyVulkanEnabled] ?: true
      }
    }
  }

  suspend fun setVulkanEnabled(enabled: Boolean, source: EventSource = EventSource.UI) {
    _vulkanEnabled.value = enabled
    runCatching {
      context.runtimePrefsDataStore.edit { prefs ->
        prefs[keyVulkanEnabled] = enabled
      }
    }
    eventBus.emit(
      type = EventType.VULKAN_SETTING_CHANGED,
      source = source,
      summary = if (enabled) {
        "Vulkan compute enabled: preferring Burn Vulkan GPU wherever supported"
      } else {
        "Vulkan compute disabled: using XNNPACK CPU fallback across all workloads"
      },
      payload = mapOf("vulkan_enabled" to enabled.toString()),
    )
  }
}
