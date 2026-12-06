# ExecuLab X Architecture

## Single Source of Truth

ExecuLab X enforces a unified, event-driven service architecture across three control surfaces:
1. **Jetpack Compose UI** (`feature/*`, `ExecuLabViewModel`, `VulkanSlidingPanel`, `LiveStreamCapturePanel`)
2. **Embedded Chaquopy Python & `execlab` SDK** (`python/bridge/PythonBridge.kt`, `src/main/python/execlab/*`)
3. **JSON-RPC 2.0 MCP Control Plane + Cloudflare Quick Tunnel** (`mcp/server/McpServer.kt`, `mcp/transport/McpHttpTransport.kt`, `mcp/tunnel/CloudflareTunnelService.kt`, `mcp/tools/*`)

All three surfaces mutate and query the exact same `ApplicationServiceRegistry` Kotlin services backed by:
- **Room Database** (`ExecuLabDatabase`): projects, workspace file index, Python sessions, models, tensors, datasets, benchmarks, experiments, workflows, jobs, audit events, and MCP request logs.
- **AppStateRepository**: reactive `StateFlow` snapshots consumed simultaneously by Compose UI, `execlab.app.status()`, and `execlab://app/status` MCP resources.
- **RuntimePreferences (DataStore)**: persistent global Vulkan ON/OFF switch exposed via the edge-anchored **Vulkan Sliding Panel** (`VulkanSlidingPanel`) to switch between **Burn Vulkan GPU (WGPU)** and **XNNPACK / Burn Flex CPU** across inference, training, and benchmarks.
- **ApplicationEventBus**: monotonic sequenced event stream (`SharedFlow` + persisted `AuditEventEntity`) emitted on every UI, Python, MCP, or system mutation with optimistic revision tracking (`RevisionConflictException`).

## Runtime Stack (`arm64-v8a` Only)

```
Compose UI / MCP Client (Local or trycloudflare.com) / Python SDK
                              |
                              v
                  ApplicationServiceRegistry
   +------+------+------+------+------+--------+-----------+
   |Proj  | FS   | Py   |Model |Train |Compute |Multimodal |
   |Svc   | Svc  | Eng  |Svc   |Svc   |Runtime |Extractor  |
   +------+------+------+------+------+--------+-----------+
     |      |       |      |      |       |          |
     v      v       v      v      v       v          v
  Room  AppFiles Chaquopy .weights.json Rust Burn  Text / Image /
   DB   Sandbox  CPython  & .zip Bundle (WGPU/Flex) Video / Audio /
                 3.11+NumPy             + XNNPACK   CameraX Live
```

## Key Subsystems
- **Rust Burn Engine (`rust/burn_lab`, `libburn_lab.so` + `BurnNativeBridge.kt`)**: Compiled in CI for `aarch64-linux-android` (`arm64-v8a`) with Burn 0.22 `wgpu` (Vulkan GPU) and `flex` (CPU) backends, paired with `ComputeRuntimeEngine.kt` and `XNNPACK` CPU fallback.
- **Variable Neural Architectures & Portable Weight Export**: Supports configurable layers (`linear`, `conv1d`, `layernorm`, `residual`) and activations (`relu`, `gelu`, `tanh`, `sigmoid`, `linear`), exporting directly to standalone `.weights.json` files or portable `.zip` weight bundles (with Python/NumPy loader) — zero `.pte` or external PyTorch host required.
- **Multimodal Datasets & Live Streams (`MultimodalFeatureExtractor.kt`, `LiveStreamCapturePanel.kt`)**: Feature extraction for text corpora (primary focus), image files, video files (`MediaMetadataRetriever`), live `AudioRecord` PCM spectrum streams, and live CameraX Y-plane video streams.
- **Chaquopy Embedded Python 3.11 + NumPy (`arm64-v8a`)**: Persistent isolated project sessions (`runner.py`), `sys.settrace` cooperative timeout/cancellation, live stdout/stderr streaming, filesystem diff-syncing back to Room `FileEntryEntity`, and zero-JSON-overhead `.npy` binary tensor transfer.
- **MCP Server & Cloudflare Tunnel (`libcloudflared.so`)**: Localhost-first (`127.0.0.1:8765`) HTTP POST `/mcp` + SSE `/events` plus one-tap Cloudflare Quick Tunnel (`cloudflared tunnel --url ... --no-autoupdate`) exposing `https://*.trycloudflare.com` with strict HTTP 401 Bearer token enforcement whenever remote/tunnel access is active.
