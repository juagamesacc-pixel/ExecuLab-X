package com.example.execlab.model.benchmarking

import android.os.Debug
import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import com.example.execlab.core.common.JobType
import com.example.execlab.core.common.ModelFormat
import com.example.execlab.core.database.BenchmarkDao
import com.example.execlab.core.database.BenchmarkEntity
import com.example.execlab.core.database.JobEntity
import com.example.execlab.core.events.ApplicationEventBus
import com.example.execlab.core.jobmanager.JobService
import com.example.execlab.executorch.hardware.HardwareService
import com.example.execlab.model.registry.ModelService
import com.example.execlab.runtime.ComputeRuntimeEngine
import com.example.execlab.runtime.RuntimeInputSpec
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

class BenchmarkService(
  private val benchmarkDao: BenchmarkDao,
  private val modelService: ModelService,
  private val runtimeEngine: ComputeRuntimeEngine,
  private val hardwareService: HardwareService,
  private val jobService: JobService,
  private val eventBus: ApplicationEventBus,
) {
  suspend fun runBenchmark(
    modelId: String,
    methodName: String = "forward",
    requestedBackend: BackendType = BackendType.AUTO,
    inputs: List<RuntimeInputSpec>,
    warmupRuns: Int = 3,
    measuredRuns: Int = 20,
    source: EventSource = EventSource.UI,
  ): BenchmarkEntity = withContext(Dispatchers.IO) {
    val model = modelService.getModel(modelId) ?: throw IllegalArgumentException("Model not found: $modelId")
    require(model.format == ModelFormat.BURN_WEIGHTS.wireName || model.format == ModelFormat.MODEL_BUNDLE.wireName) {
      "Cannot benchmark non-executable artifact (${model.format})"
    }

    val startThermal = hardwareService.readThermals().firstOrNull()?.celsius
    repeat(warmupRuns.coerceAtLeast(0)) {
      runtimeEngine.execute(model.id, model.artifactPath, methodName, requestedBackend, inputs)
    }

    val latencies = mutableListOf<Double>()
    var peakMem = 0.0
    var actualBackend = requestedBackend.displayName
    var fallbackOccurred = false

    val runs = measuredRuns.coerceIn(1, 500)
    for (i in 0 until runs) {
      val report = runtimeEngine.execute(model.id, model.artifactPath, methodName, requestedBackend, inputs)
      latencies.add(report.latencyMs)
      actualBackend = report.actualBackend
      fallbackOccurred = report.cpuFallback
      val pss = runCatching { Debug.getPss() / 1024.0 }.getOrDefault(0.0)
      if (pss > peakMem) peakMem = pss
    }

    val endThermal = hardwareService.readThermals().firstOrNull()?.celsius
    val sorted = latencies.sorted()
    val median = percentile(sorted, 0.50)
    val p90 = percentile(sorted, 0.90)
    val p95 = percentile(sorted, 0.95)
    val mean = latencies.average().coerceAtLeast(1e-6)

    val entity = BenchmarkEntity(
      id = IdGenerator.newId("bmk"),
      modelId = model.id,
      methodName = methodName,
      requestedBackend = requestedBackend.wireName,
      actualBackend = actualBackend,
      warmupRuns = warmupRuns,
      measuredRuns = runs,
      medianLatencyMs = median,
      p90LatencyMs = p90,
      p95LatencyMs = p95,
      minLatencyMs = sorted.firstOrNull() ?: 0.0,
      maxLatencyMs = sorted.lastOrNull() ?: 0.0,
      throughputPerSec = 1000.0 / mean,
      peakMemoryMb = peakMem,
      thermalStartC = startThermal,
      thermalEndC = endThermal,
      fallbackOccurred = fallbackOccurred,
      notes = if (fallbackOccurred) "Fallback occurred: requested ${requestedBackend.wireName}, ran on $actualBackend" else "Executed on $actualBackend",
      createdAtMs = System.currentTimeMillis(),
    )
    benchmarkDao.upsert(entity)
    eventBus.emit(
      type = EventType.BENCHMARK_COMPLETED,
      source = source,
      summary = "Benchmark '${model.name}': median=${"%.2f".format(median)} ms ($actualBackend)",
      projectId = model.projectId,
      resourceId = entity.id,
      payload = mapOf(
        "medianMs" to "%.3f".format(median),
        "p95Ms" to "%.3f".format(p95),
        "actualBackend" to actualBackend,
      ),
    )
    entity
  }

  suspend fun launchBenchmarkJob(
    modelId: String,
    methodName: String,
    backends: List<BackendType>,
    inputs: List<RuntimeInputSpec>,
    warmupRuns: Int = 3,
    measuredRuns: Int = 15,
    source: EventSource = EventSource.UI,
  ): JobEntity {
    val model = modelService.getModel(modelId) ?: throw IllegalArgumentException("Model not found: $modelId")
    return jobService.submitJob(
      type = JobType.BENCHMARK,
      title = "Benchmark ${model.name} (${backends.joinToString { it.wireName }})",
      projectId = model.projectId,
      source = source,
    ) { ctx ->
      val results = JSONArray()
      backends.forEachIndexed { idx, backend ->
        ctx.log("Running ${backend.wireName}...")
        val bmk = runBenchmark(model.id, methodName, backend, inputs, warmupRuns, measuredRuns, source)
        results.put(
          JSONObject().apply {
            put("id", bmk.id)
            put("requested", bmk.requestedBackend)
            put("actual", bmk.actualBackend)
            put("median_ms", bmk.medianLatencyMs)
            put("p90_ms", bmk.p90LatencyMs)
            put("p95_ms", bmk.p95LatencyMs)
            put("throughput_ips", bmk.throughputPerSec)
            put("fallback", bmk.fallbackOccurred)
          }
        )
        ctx.reportProgress((idx + 1).toFloat() / backends.size.coerceAtLeast(1))
      }
      results.toString()
    }
  }

  suspend fun getBenchmarksForModel(modelId: String): List<BenchmarkEntity> = benchmarkDao.getForModel(modelId)

  private fun percentile(sorted: List<Double>, p: Double): Double {
    if (sorted.isEmpty()) return 0.0
    val idx = ((sorted.size - 1) * p).toInt().coerceIn(0, sorted.lastIndex)
    return sorted[idx]
  }
}
