package com.example.execlab.core.database

import androidx.room.Entity
import androidx.room.Index
import androidx.room.PrimaryKey

@Entity(tableName = "projects")
data class ProjectEntity(
  @PrimaryKey val id: String,
  val name: String,
  val description: String,
  val rootRelativePath: String,
  val activeBackend: String,
  val createdAtMs: Long,
  val updatedAtMs: Long,
  val revision: Long = 1L,
)

@Entity(
  tableName = "file_entries",
  indices = [Index("projectId"), Index(value = ["projectId", "relativePath"], unique = true)],
)
data class FileEntryEntity(
  @PrimaryKey val id: String,
  val projectId: String,
  val relativePath: String,
  val name: String,
  val isDirectory: Boolean,
  val sizeBytes: Long,
  val sha256: String,
  val mimeType: String,
  val updatedAtMs: Long,
  val lastModifiedBy: String,
  val revision: Long = 1L,
)

@Entity(tableName = "models")
data class ModelEntity(
  @PrimaryKey val id: String,
  val projectId: String,
  val name: String,
  val artifactPath: String,
  val format: String,
  val fileSizeBytes: Long,
  val sha256: String,
  val importedAtMs: Long,
  val runtimeVersion: String,
  val exportMetadataJson: String,
  val methodsJson: String,
  val inputSchemasJson: String,
  val outputSchemasJson: String,
  val supportedBackendsJson: String,
  val selectedBackend: String,
  val loadStatus: String,
  val validationStatus: String,
  val description: String,
  val lastModifiedBy: String,
  val revision: Long = 1L,
)

@Entity(tableName = "tensors")
data class TensorEntity(
  @PrimaryKey val id: String,
  val projectId: String,
  val name: String,
  val shapeJson: String,
  val dtype: String,
  val elementCount: Long,
  val byteSize: Long,
  val dataFilePath: String,
  val minVal: Double,
  val maxVal: Double,
  val meanVal: Double,
  val stdVal: Double,
  val previewJson: String,
  val createdAtMs: Long,
  val lastModifiedBy: String,
  val revision: Long = 1L,
)

@Entity(tableName = "datasets")
data class DatasetEntity(
  @PrimaryKey val id: String,
  val projectId: String,
  val name: String,
  val format: String,
  val filePath: String,
  val rowCount: Long,
  val columnCount: Int,
  val schemaJson: String,
  val summaryJson: String,
  val createdAtMs: Long,
  val updatedAtMs: Long,
  val lastModifiedBy: String,
  val revision: Long = 1L,
)

@Entity(tableName = "experiments")
data class ExperimentEntity(
  @PrimaryKey val id: String,
  val projectId: String,
  val name: String,
  val modelId: String?,
  val methodName: String?,
  val backendRequested: String,
  val backendActual: String,
  val status: String,
  val latencyMs: Double,
  val inputSummaryJson: String,
  val outputSummaryJson: String,
  val metricsJson: String,
  val notes: String,
  val createdAtMs: Long,
  val createdBy: String,
  val revision: Long = 1L,
  val datasetId: String? = null,
  val scriptPath: String? = null,
  val configJson: String = "{}",
  val parametersJson: String = "{}",
  val logsText: String = "",
  val runtimeInfoJson: String = "{}",
)

@Entity(tableName = "benchmarks")
data class BenchmarkEntity(
  @PrimaryKey val id: String,
  val modelId: String,
  val methodName: String,
  val requestedBackend: String,
  val actualBackend: String,
  val warmupRuns: Int,
  val measuredRuns: Int,
  val medianLatencyMs: Double,
  val p90LatencyMs: Double,
  val p95LatencyMs: Double,
  val minLatencyMs: Double,
  val maxLatencyMs: Double,
  val throughputPerSec: Double,
  val peakMemoryMb: Double,
  val thermalStartC: Double?,
  val thermalEndC: Double?,
  val fallbackOccurred: Boolean,
  val notes: String,
  val createdAtMs: Long,
)

@Entity(tableName = "jobs")
data class JobEntity(
  @PrimaryKey val id: String,
  val projectId: String?,
  val type: String,
  val title: String,
  val status: String,
  val progress: Float,
  val source: String,
  val startedAtMs: Long,
  val updatedAtMs: Long,
  val endedAtMs: Long?,
  val logsText: String,
  val resultJson: String?,
  val errorMessage: String?,
  val cancellable: Boolean,
)

@Entity(tableName = "audit_events")
data class AuditEventEntity(
  @PrimaryKey val eventId: String,
  val sequence: Long,
  val type: String,
  val timestampMs: Long,
  val projectId: String?,
  val resourceId: String?,
  val revision: Long,
  val source: String,
  val summary: String,
  val payloadJson: String,
)

@Entity(tableName = "mcp_request_logs")
data class McpRequestLogEntity(
  @PrimaryKey val id: String,
  val jsonRpcId: String?,
  val method: String,
  val toolOrResourceName: String?,
  val paramsJson: String,
  val status: String,
  val durationMs: Long,
  val clientLabel: String,
  val errorCode: Int?,
  val errorMessage: String?,
  val timestampMs: Long,
)

@Entity(tableName = "python_sessions")
data class PythonSessionEntity(
  @PrimaryKey val id: String,
  val projectId: String,
  val name: String,
  val status: String,
  val variablesCount: Int,
  val lastExecutionId: String?,
  val createdAtMs: Long,
  val updatedAtMs: Long,
)

@Entity(tableName = "workflows")
data class WorkflowEntity(
  @PrimaryKey val id: String,
  val projectId: String,
  val name: String,
  val description: String,
  val stepsJson: String,
  val lastStatus: String,
  val lastRunAtMs: Long?,
  val updatedAtMs: Long,
  val revision: Long = 1L,
)

@Entity(tableName = "training_models")
data class TrainingModelEntity(
  @PrimaryKey val id: String,
  val projectId: String,
  val name: String,
  val framework: String, // native_kotlin_mlp | python_numpy_nn | python_custom_script
  val architectureType: String, // mlp_classifier | mlp_regressor | linear_logistic | custom_python
  val inputDim: Int,
  val outputDim: Int,
  val layersJson: String,
  val lossFunction: String, // cross_entropy | mse | bce
  val optimizerType: String, // sgd | adam
  val pythonDefinitionCode: String,
  val parameterCount: Long,
  val status: String, // DRAFT | TRAINED | EXPORTED
  val latestCheckpointId: String?,
  val exportedPteModelId: String?,
  val notes: String,
  val createdAtMs: Long,
  val updatedAtMs: Long,
  val revision: Long = 1L,
)

@Entity(tableName = "training_jobs")
data class TrainingJobEntity(
  @PrimaryKey val id: String,
  val projectId: String,
  val trainingModelId: String,
  val datasetId: String,
  val enginePath: String, // native_kotlin | python_numpy
  val status: String, // QUEUED | RUNNING | PAUSED | COMPLETED | FAILED | CANCELLED
  val featureColumnsJson: String,
  val labelColumn: String,
  val splitConfigJson: String,
  val hyperparamsJson: String,
  val currentEpoch: Int,
  val totalEpochs: Int,
  val currentBatch: Int,
  val totalBatches: Int,
  val currentLr: Double,
  val trainLoss: Double,
  val valLoss: Double,
  val trainAccuracy: Double,
  val valAccuracy: Double,
  val bestValLoss: Double,
  val metricsHistoryJson: String,
  val logsText: String,
  val errorTraceback: String,
  val durationMs: Long,
  val datasetInfoJson: String,
  val startedAtMs: Long,
  val updatedAtMs: Long,
  val endedAtMs: Long?,
)

@Entity(tableName = "training_checkpoints")
data class TrainingCheckpointEntity(
  @PrimaryKey val id: String,
  val projectId: String,
  val trainingModelId: String,
  val trainingJobId: String,
  val epoch: Int,
  val weightsFilePath: String,
  val format: String, // execlab_ckpt_json | python_npz_ckpt
  val trainLoss: Double,
  val valLoss: Double,
  val valAccuracy: Double,
  val parameterCount: Long,
  val metricsSnapshotJson: String,
  val isBest: Boolean,
  val createdAtMs: Long,
)

