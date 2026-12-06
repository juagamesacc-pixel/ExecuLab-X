package com.example.execlab.core.jobmanager

import android.content.Context
import androidx.work.CoroutineWorker
import androidx.work.Data
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import com.example.execlab.core.common.JobStatus
import com.example.execlab.core.common.JobType
import com.example.execlab.core.database.JobDao
import com.example.execlab.core.database.JobEntity
import com.example.execlab.core.events.ApplicationEventBus
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeout
import java.util.concurrent.ConcurrentHashMap

class JobExecutionContext(
  val jobId: String,
  private val onProgress: suspend (Float, String?) -> Unit,
  private val onLog: suspend (String) -> Unit,
) {
  suspend fun reportProgress(progress: Float, logLine: String? = null) {
    onProgress(progress.coerceIn(0f, 1f), logLine)
  }

  suspend fun log(line: String) {
    onLog(line)
  }
}

class JobService(
  private val context: Context,
  private val jobDao: JobDao,
  private val eventBus: ApplicationEventBus,
) {
  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private val activeCoroutines = ConcurrentHashMap<String, Job>()
  private val customCancelHooks = ConcurrentHashMap<String, () -> Unit>()

  private val _activeJobCount = MutableStateFlow(0)
  val activeJobCount: StateFlow<Int> = _activeJobCount.asStateFlow()

  val allJobs: Flow<List<JobEntity>> = jobDao.observeAll()

  suspend fun getJob(jobId: String): JobEntity? = jobDao.getById(jobId)

  suspend fun submitJob(
    type: JobType,
    title: String,
    projectId: String?,
    source: EventSource,
    timeoutMs: Long? = null,
    cancellable: Boolean = true,
    onCancelHook: (() -> Unit)? = null,
    block: suspend (JobExecutionContext) -> String?,
  ): JobEntity {
    val jobId = IdGenerator.newId("job")
    val now = System.currentTimeMillis()
    val initial = JobEntity(
      id = jobId,
      projectId = projectId,
      type = type.name,
      title = title,
      status = JobStatus.QUEUED.name,
      progress = 0f,
      source = source.wireName,
      startedAtMs = now,
      updatedAtMs = now,
      endedAtMs = null,
      logsText = "[queued] $title",
      resultJson = null,
      errorMessage = null,
      cancellable = cancellable,
    )
    jobDao.upsert(initial)
    if (onCancelHook != null) {
      customCancelHooks[jobId] = onCancelHook
    }
    emitJobEvent(initial, source)

    val coroutine = scope.launch {
      _activeJobCount.value = activeCoroutines.size
      updateStatus(jobId, JobStatus.RUNNING, 0.05f, "[running] Started", source = source)
      val ctx = JobExecutionContext(
        jobId = jobId,
        onProgress = { prog, line ->
          val current = jobDao.getById(jobId) ?: return@JobExecutionContext
          val nextLogs = if (line != null) appendLog(current.logsText, line) else current.logsText
          val updated = current.copy(
            progress = prog,
            logsText = nextLogs,
            updatedAtMs = System.currentTimeMillis(),
          )
          jobDao.upsert(updated)
          emitJobEvent(updated, source)
        },
        onLog = { line ->
          val current = jobDao.getById(jobId) ?: return@JobExecutionContext
          val updated = current.copy(
            logsText = appendLog(current.logsText, line),
            updatedAtMs = System.currentTimeMillis(),
          )
          jobDao.upsert(updated)
        },
      )

      try {
        val resultJson = if (timeoutMs != null && timeoutMs > 0L) {
          withTimeout(timeoutMs) { block(ctx) }
        } else {
          block(ctx)
        }
        val current = jobDao.getById(jobId)
        val finished = (current ?: initial).copy(
          status = JobStatus.COMPLETED.name,
          progress = 1f,
          updatedAtMs = System.currentTimeMillis(),
          endedAtMs = System.currentTimeMillis(),
          resultJson = resultJson,
          logsText = appendLog(current?.logsText ?: initial.logsText, "[completed]"),
        )
        jobDao.upsert(finished)
        emitJobEvent(finished, source)
      } catch (_: TimeoutCancellationException) {
        val current = jobDao.getById(jobId)
        val timedOut = (current ?: initial).copy(
          status = JobStatus.TIMED_OUT.name,
          updatedAtMs = System.currentTimeMillis(),
          endedAtMs = System.currentTimeMillis(),
          errorMessage = "Job timed out after ${timeoutMs}ms",
          logsText = appendLog(current?.logsText ?: initial.logsText, "[timed_out]"),
        )
        jobDao.upsert(timedOut)
        emitJobEvent(timedOut, source)
      } catch (_: CancellationException) {
        val current = jobDao.getById(jobId)
        val cancelled = (current ?: initial).copy(
          status = JobStatus.CANCELLED.name,
          updatedAtMs = System.currentTimeMillis(),
          endedAtMs = System.currentTimeMillis(),
          logsText = appendLog(current?.logsText ?: initial.logsText, "[cancelled]"),
        )
        jobDao.upsert(cancelled)
        emitJobEvent(cancelled, source)
      } catch (t: Throwable) {
        val current = jobDao.getById(jobId)
        val failed = (current ?: initial).copy(
          status = JobStatus.FAILED.name,
          updatedAtMs = System.currentTimeMillis(),
          endedAtMs = System.currentTimeMillis(),
          errorMessage = t.message ?: t::class.java.simpleName,
          logsText = appendLog(
            current?.logsText ?: initial.logsText,
            "[failed] ${t.message ?: t::class.java.simpleName}",
          ),
        )
        jobDao.upsert(failed)
        emitJobEvent(failed, source)
      } finally {
        activeCoroutines.remove(jobId)
        customCancelHooks.remove(jobId)
        _activeJobCount.value = activeCoroutines.size
      }
    }

    activeCoroutines[jobId] = coroutine
    _activeJobCount.value = activeCoroutines.size
    return initial
  }

  suspend fun cancelJob(jobId: String, source: EventSource = EventSource.UI): Boolean {
    customCancelHooks[jobId]?.invoke()
    val job = activeCoroutines.remove(jobId)
    job?.cancel()
    val current = jobDao.getById(jobId) ?: return false
    if (current.status == JobStatus.QUEUED.name || current.status == JobStatus.RUNNING.name) {
      val updated = current.copy(
        status = JobStatus.CANCELLED.name,
        updatedAtMs = System.currentTimeMillis(),
        endedAtMs = System.currentTimeMillis(),
        logsText = appendLog(current.logsText, "[cancelled by ${source.wireName}]"),
      )
      jobDao.upsert(updated)
      emitJobEvent(updated, source)
      return true
    }
    return false
  }

  fun scheduleDeferrableWork(tag: String, jobTitle: String) {
    val data = Data.Builder().putString("job_title", jobTitle).build()
    val request = OneTimeWorkRequestBuilder<ExecuLabMaintenanceWorker>()
      .addTag(tag)
      .setInputData(data)
      .build()
    runCatching { WorkManager.getInstance(context).enqueue(request) }
  }

  private suspend fun updateStatus(
    jobId: String,
    status: JobStatus,
    progress: Float,
    logLine: String,
    source: EventSource,
  ) {
    val current = jobDao.getById(jobId) ?: return
    val updated = current.copy(
      status = status.name,
      progress = progress,
      updatedAtMs = System.currentTimeMillis(),
      logsText = appendLog(current.logsText, logLine),
    )
    jobDao.upsert(updated)
    emitJobEvent(updated, source)
  }

  private suspend fun emitJobEvent(entity: JobEntity, source: EventSource) {
    eventBus.emit(
      type = EventType.JOB_UPDATED,
      source = source,
      summary = "${entity.title} (${entity.status})",
      projectId = entity.projectId,
      resourceId = entity.id,
      payload = mapOf(
        "status" to entity.status,
        "progress" to entity.progress.toString(),
        "type" to entity.type,
      ),
    )
  }

  private fun appendLog(existing: String, line: String): String {
    val combined = if (existing.isEmpty()) line else "$existing\n$line"
    return if (combined.length > 32768) combined.takeLast(32768) else combined
  }
}

class ExecuLabMaintenanceWorker(
  appContext: Context,
  params: WorkerParameters,
) : CoroutineWorker(appContext, params) {
  override suspend fun doWork(): Result {
    // Performs background cache hygiene & integrity checks when scheduled by WorkManager
    val tmpDir = java.io.File(applicationContext.cacheDir, "execlab_tmp")
    if (tmpDir.exists()) {
      val cutoff = System.currentTimeMillis() - 24L * 60 * 60 * 1000
      tmpDir.listFiles()?.filter { it.lastModified() < cutoff }?.forEach { it.deleteRecursively() }
    }
    return Result.success()
  }
}
