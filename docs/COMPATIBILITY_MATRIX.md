# ExecuLab X Compatibility Matrix

| Component | Version / Configuration | Notes & Verification |
|---|---|---|
| **Android Gradle Plugin (AGP)** | Pre-configured project version | Single `:app` module layout required by Chaquopy |
| **Compile / Target / Min SDK** | `compileSdk = 36` / `targetSdk = 36` / `minSdk = 24` | Android 7.0+ through Android 16 |
| **Target ABI** | `arm64-v8a` ONLY (`x86_64` removed) | Tailored for modern 64-bit ARM64 phones and tablets |
| **Compute & Training Runtime** | Rust Burn `0.22` (`wgpu` Vulkan + `flex` CPU) + XNNPACK CPU fallback | Built as `libburn_lab.so` via `BurnNativeBridge`; controlled globally by Vulkan Sliding Panel |
| **Model Artifact Formats** | `.weights.json`, `_weights.zip` bundles, `.npy` tensors | Direct weight serialization & Python NumPy loader (no `.pte` required) |
| **Multimodal & Live Capture** | Text vectorizer, Photo/Video picker, CameraX `1.4.2`, `AudioRecord` | Text corpora, image/video files, live PCM audio & live camera Y-plane streams |
| **Embedded Python** | Chaquopy `17.2.0` — CPython `3.11` (`arm64-v8a`) | Built with `/usr/bin/python3.11`; includes bundled `numpy` wheel |
| **Persistence** | AndroidX Room + DataStore Preferences | Durable workspace state, global Vulkan setting, audit log, and security policy |
| **Background Execution** | WorkManager `2.10.0` + Kotlin Coroutines | Managed cancellation, timeouts, and job history |
| **MCP Protocol & Tunnel** | JSON-RPC `2.0` (`2024-11-05`) + `libcloudflared.so` (`trycloudflare`) | Local `/mcp` + `/sse` + optional HTTPS Cloudflare quick tunnel with Bearer auth |
| **CI Packaging** | `.github/workflows/build-arm64-apk.yml` | Builds & caches `.so` binaries (`burn-arm64-so`, `cloudflared-arm64-so`), injects into `jniLibs/arm64-v8a`, builds APK directly (`-x test -x lint`) |

## Host JVM vs Physical `arm64-v8a` Device Matrix
- **Host JVM / Robolectric (`testDebugUnitTest`)**: Verifies Room persistence, `NpyCodec` binary serialization, `TensorService`, `FilesystemService` path traversal prevention, `ProjectService` optimistic revisions, Burn `.weights.json` / `.zip` bundle validation & execution, `RuntimePreferences` Vulkan ON/OFF switch, `MultimodalFeatureExtractor` pipelines, variable layer training (`conv1d`/`layernorm`/`residual`/`gelu`), `McpServer` + `McpHttpTransport` Bearer/Cloudflare auth enforcement, and Compose UI rendering.
- **Physical `arm64-v8a` Android Device**: Executes native `libburn_lab.so` (Burn Vulkan WGPU + Flex CPU), `libpython3.11.so` (Chaquopy), and `libcloudflared.so` (`trycloudflare`) directly on ARM64 hardware.
