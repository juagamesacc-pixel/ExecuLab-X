# ExecuLab X Architecture

## Single Source of Truth

ExecuLab X enforces a unified, event-driven service architecture across three control surfaces:
1. **Jetpack Compose UI** (`feature/*`, `ExecuLabViewModel`)
2. **Embedded Chaquopy Python & `execlab` SDK** (`python/bridge/PythonBridge.kt`, `src/main/python/execlab/*`)
3. **JSON-RPC 2.0 MCP Control Plane** (`mcp/server/McpServer.kt`, `mcp/transport/McpHttpTransport.kt`, `mcp/tools/*`)

All three surfaces mutate and query the exact same `ApplicationServiceRegistry` Kotlin services backed by:
- **Room Database** (`ExecuLabDatabase`): projects, workspace file index, Python sessions, models, tensors, datasets, benchmarks, experiments, workflows, jobs, audit events, and MCP request logs.
- **AppStateRepository**: reactive `StateFlow` snapshots consumed simultaneously by Compose UI, `execlab.app.status()`, and `execlab://app/status` MCP resources.
- **ApplicationEventBus**: monotonic sequenced event stream (`SharedFlow` + persisted `AuditEventEntity`) emitted on every UI, Python, MCP, or system mutation with optimistic revision tracking (`RevisionConflictException`).

## Runtime Stack

```
Compose UI / MCP Client / Python Script (execlab SDK)
                      |
                      v
         ApplicationServiceRegistry
   +------+------+------+------+------+------+
   |Proj  | FS   | Py   |Model |Infer |Tensor|
   |Svc   | Svc  | Eng  |Svc   |Svc   |Svc   |
   +------+------+------+------+------+------+
     |      |       |      |      |       |
     v      v       v      v      v       v
  Room  AppFiles Chaquopy ExecuTorch .npy Binary
   DB   Sandbox  CPython  Vulkan AAR   Codec
```

## Key Subsystems
- **Chaquopy Embedded Python 3.11 + NumPy**: Persistent isolated project sessions (`runner.py`), `sys.settrace` cooperative timeout/cancellation, live stdout/stderr streaming, filesystem diff-syncing back to Room `FileEntryEntity`, and zero-JSON-overhead `.npy` binary tensor transfer.
- **ExecuTorch Engine (`org.pytorch:executorch-android-vulkan:1.1.0`)**: Authentic `Module`, `EValue`, and `Tensor` invocation supporting `.pte` validation, format discrimination (`pte`, `pytorch_source`, `bundle`, `metadata`, `experimental`), dynamic shape overrides, and honest backend/fallback telemetry.
- **MCP Server**: Localhost-first (`127.0.0.1:8765`) HTTP POST `/mcp` + SSE `/events` (with opt-in LAN remote access protected by constant-time Bearer token auth), granular capability toggles, path-traversal protection, approval gating, and secret redaction.
