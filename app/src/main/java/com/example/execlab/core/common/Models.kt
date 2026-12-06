package com.example.execlab.core.common

import java.util.UUID

enum class EventSource(val wireName: String) {
  UI("ui"),
  MCP("mcp"),
  PYTHON("python"),
  SYSTEM("system"),
}

enum class EventType {
  PROJECT_CREATED,
  PROJECT_UPDATED,
  PROJECT_DELETED,
  FILE_CREATED,
  FILE_UPDATED,
  FILE_RENAMED,
  FILE_MOVED,
  FILE_DELETED,
  DIRECTORY_CREATED,
  PYTHON_EXECUTION_STARTED,
  PYTHON_OUTPUT_RECEIVED,
  PYTHON_EXECUTION_COMPLETED,
  PYTHON_EXECUTION_FAILED,
  PYTHON_SESSION_UPDATED,
  PYTHON_PACKAGE_CHANGED,
  MODEL_IMPORTED,
  MODEL_VALIDATED,
  MODEL_LOADED,
  MODEL_UNLOADED,
  MODEL_UPDATED,
  MODEL_REMOVED,
  INFERENCE_STARTED,
  INFERENCE_PROGRESS,
  INFERENCE_COMPLETED,
  INFERENCE_FAILED,
  CONFIGURATION_UPDATED,
  TENSOR_CREATED,
  TENSOR_UPDATED,
  DATASET_IMPORTED,
  DATASET_UPDATED,
  HARDWARE_TELEMETRY_UPDATED,
  BENCHMARK_COMPLETED,
  EXPERIMENT_CREATED,
  WORKFLOW_UPDATED,
  JOB_UPDATED,
  TRAINING_MODEL_CREATED,
  TRAINING_STARTED,
  TRAINING_PROGRESS,
  TRAINING_COMPLETED,
  TRAINING_FAILED,
  TRAINING_STOPPED,
  CHECKPOINT_SAVED,
  TRAINING_EVALUATED,
  MODEL_EXPORTED,
  VULKAN_SETTING_CHANGED,
  MCP_SERVER_STATUS_CHANGED,
  MCP_REQUEST_RECEIVED,
  TUNNEL_STATUS_CHANGED,
  SECURITY_APPROVAL_REQUIRED,
  SECURITY_POLICY_UPDATED,
}

enum class JobType {
  PYTHON_EXECUTION,
  MODEL_IMPORT,
  MODEL_EXPORT,
  INFERENCE_BATCH,
  BENCHMARK,
  DATASET_PROCESSING,
  TRAINING,
  STREAMING_INFERENCE,
  FILE_OPERATION,
  AUTOMATION_WORKFLOW,
}

enum class JobStatus {
  QUEUED,
  RUNNING,
  COMPLETED,
  FAILED,
  CANCELLED,
  TIMED_OUT,
}

enum class BackendType(val wireName: String, val displayName: String) {
  AUTO("auto", "Auto (Vulkan if ON -> XNNPACK)"),
  VULKAN("vulkan", "Burn Vulkan GPU (WGPU)"),
  XNNPACK("xnnpack", "XNNPACK / Burn CPU"),
  CPU_REFERENCE("cpu_ref", "Portable CPU Fallback"),
}

enum class ModelFormat(val wireName: String, val displayName: String, val directlyExecutable: Boolean) {
  BURN_WEIGHTS("weights_json", "Burn Weights (.json)", true),
  MODEL_BUNDLE("bundle", "ExecuLab Weight Bundle (.zip)", true),
  PYTORCH_SOURCE("pytorch_source", "Python / Weight Source (.py/.pt)", false),
  NPY_WEIGHTS("npy", "NumPy Tensor/Weights (.npy)", false),
  TOKENIZER_METADATA("metadata", "Tokenizer / Vocab / Metadata", false),
  EXPERIMENTAL_BINARY("experimental", "Binary Weights / Custom (.bin/.safetensors)", false),
}

enum class ModelValidationStatus {
  UNVERIFIED,
  VALID_BURN_ARTIFACT,
  VALID_BUNDLE,
  INVALID_HEADER,
  UNSUPPORTED_FORMAT,
  CORRUPTED,
}

enum class ModelLoadStatus {
  UNLOADED,
  LOADING,
  LOADED,
  ERROR,
}

enum class TensorDtype(
  val wireName: String,
  val byteSize: Int,
  val npyDescr: String,
) {
  FLOAT32("float32", 4, "<f4"),
  FLOAT64("float64", 8, "<f8"),
  INT32("int32", 4, "<i4"),
  INT64("int64", 8, "<i8"),
  INT16("int16", 2, "<i2"),
  INT8("int8", 1, "|i1"),
  UINT8("uint8", 1, "|u1"),
  BOOL("bool", 1, "|b1"),
  ;

  companion object {
    fun fromWire(value: String): TensorDtype =
      entries.firstOrNull { it.wireName.equals(value.trim(), ignoreCase = true) } ?: FLOAT32

    fun fromNpyDescr(descr: String): TensorDtype =
      entries.firstOrNull { it.npyDescr == descr || it.npyDescr.drop(1) == descr.drop(1) } ?: FLOAT32
  }
}

enum class TrustLevel {
  TRUSTED_USER,
  LLM_AWAITING_APPROVAL,
  APPROVED_PROJECT_SCOPED,
  RESTRICTED_AUTOMATED,
}

enum class SecurityViolationException(val code: Int) {
  PATH_TRAVERSAL(-32010),
}

class RevisionConflictException(
  val resourceId: String,
  val expectedRevision: Long,
  val actualRevision: Long,
) : IllegalStateException(
  "Revision conflict on $resourceId: expected $expectedRevision, actual $actualRevision"
)

class PathSecurityException(message: String) : SecurityException(message)

class ApprovalRequiredException(
  val approvalId: String,
  val summary: String,
) : SecurityException("Execution requires user approval (id=$approvalId): $summary")

object IdGenerator {
  fun newId(prefix: String): String =
    "${prefix}_${UUID.randomUUID().toString().replace("-", "").take(12)}"
}
