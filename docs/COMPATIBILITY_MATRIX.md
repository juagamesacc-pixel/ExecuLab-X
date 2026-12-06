# ExecuLab X Compatibility Matrix

| Component | Version / Configuration | Notes & Verification |
|---|---|---|
| **Android Gradle Plugin (AGP)** | Pre-configured project version | Single `:app` module layout required by Chaquopy |
| **Compile / Target / Min SDK** | `compileSdk = 36` / `targetSdk = 36` / `minSdk = 24` | Android 7.0+ through Android 16 |
| **ABIs** | `arm64-v8a`, `x86_64` (64-bit only) | Supports modern ARM64 phones/tablets and x86_64 emulators |
| **Embedded Python** | Chaquopy `17.2.0` — CPython `3.11` | Built with `/usr/bin/python3.11`; includes bundled `numpy` wheel |
| **ExecuTorch Runtime** | `org.pytorch:executorch-android-vulkan:1.1.0` | Prebuilt AAR with `Module`, `EValue`, `Tensor`, XNNPACK, Vulkan |
| **Persistence** | AndroidX Room + DataStore Preferences | Durable workspace state, audit log, and security policy |
| **Background Execution** | WorkManager `2.10.0` + Kotlin Coroutines | Managed cancellation, timeouts, and job history |
| **MCP Protocol** | JSON-RPC `2.0` (`2024-11-05` MCP spec) | HTTP `/mcp` + SSE `/events`, 55+ tools, 11 `execlab://` resources, 6 prompts |
| **Tensor Binary Interchange** | NumPy `.npy` v1.0 / v2.0 (`NpyCodec`) | `float32`, `float64`, `int32`, `int64`, `int16`, `int8`, `uint8`, `bool` |

## Host JVM vs Physical Device Matrix
- **Host JVM / Robolectric (`testDebugUnitTest`)**: Verifies Room persistence, `NpyCodec` binary serialization, `TensorService`, `FilesystemService` path traversal prevention, `ProjectService` optimistic revisions, `ModelService` artifact format validation, `McpServer` JSON-RPC 2.0 dispatch & capability gating, and Compose UI rendering.
- **ARM64 / x86_64 Android Runtime**: Executes native `libpython3.11.so` (Chaquopy) and `libexecutorch_jni.so` (ExecuTorch AAR) JNI libraries on device/emulator.
