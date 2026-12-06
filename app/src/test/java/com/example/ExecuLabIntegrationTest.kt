package com.example

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.example.execlab.app.ApplicationServiceRegistry
import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.ModelFormat
import com.example.execlab.core.common.ModelValidationStatus
import com.example.execlab.core.common.PathSecurityException
import com.example.execlab.core.common.RevisionConflictException
import com.example.execlab.core.common.TensorDtype
import com.example.execlab.model.tensor.NpyCodec
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class ExecuLabIntegrationTest {

  private lateinit var context: Context
  private lateinit var registry: ApplicationServiceRegistry

  @Before
  fun setUp() {
    context = ApplicationProvider.getApplicationContext()
    registry = ApplicationServiceRegistry(context, autoStartServerAndPython = false)
    runBlocking {
      registry.projectService.ensureDefaultProject()
      registry.hardwareService.inspectHardware(EventSource.SYSTEM)
    }
  }

  @Test
  fun `npy codec round trips float32 and int64 tensors accurately`() {
    val floats = floatArrayOf(-1.25f, 0.0f, 3.5f, 42.125f, -9.75f, 1.0f)
    val npyBytes = NpyCodec.encode(listOf(2L, 3L), TensorDtype.FLOAT32, NpyCodec.floatsToBytes(floats))
    val decoded = NpyCodec.decode(npyBytes)
    assertEquals(listOf(2L, 3L), decoded.shape)
    assertEquals(TensorDtype.FLOAT32, decoded.dtype)
    assertArrayEquals(floats, NpyCodec.bytesToFloats(decoded.rawLittleEndianBytes, decoded.dtype), 1e-6f)

    val longBytes = NpyCodec.doublesToTypedBytes(doubleArrayOf(10.0, 20.0, 30.0), TensorDtype.INT64)
    val npyLong = NpyCodec.encode(listOf(3L), TensorDtype.INT64, longBytes)
    val decodedLong = NpyCodec.decode(npyLong)
    assertEquals(listOf(3L), decodedLong.shape)
    assertEquals(TensorDtype.INT64, decodedLong.dtype)
    assertArrayEquals(longArrayOf(10L, 20L, 30L), NpyCodec.bytesToLongs(decodedLong.rawLittleEndianBytes, decodedLong.dtype))
  }

  @Test
  fun `tensor service creates transforms compares and exports npy`() = runBlocking {
    val projectId = registry.stateRepository.activeProjectId.value!!
    val a = registry.tensorService.createTensorFromDoubles(
      projectId = projectId,
      name = "tensor_a",
      shape = listOf(2L, 2L),
      dtype = TensorDtype.FLOAT32,
      values = doubleArrayOf(-2.0, 0.0, 2.0, 4.0),
      source = EventSource.UI,
    )
    val relu = registry.tensorService.transformTensor(
      tensorId = a.id,
      operation = "relu",
      source = EventSource.PYTHON,
    )
    val (_, reluFloats) = registry.tensorService.readTensorAsFloats(relu.id)
    assertArrayEquals(floatArrayOf(0f, 0f, 2f, 4f), reluFloats, 1e-6f)

    val diff = registry.tensorService.compareTensors(a.id, relu.id)
    assertTrue(diff.shapeMatch)
    assertEquals(2.0, diff.maxAbsDiff, 1e-6)

    val exportedPath = registry.tensorService.exportNpyToProject(relu.id, projectId, "outputs/relu.npy", EventSource.UI)
    assertEquals("outputs/relu.npy", exportedPath)
    val saved = registry.filesystemService.readBytes(projectId, "outputs/relu.npy")
    assertEquals(listOf(2L, 2L), NpyCodec.decode(saved).shape)
  }

  @Test
  fun `filesystem blocks path traversal and supports atomic write move search and zip bundle`() = runBlocking {
    val projectId = registry.stateRepository.activeProjectId.value!!
    var blocked = false
    try {
      registry.filesystemService.resolveSafePath(projectId, "../../etc/passwd")
    } catch (_: PathSecurityException) {
      blocked = true
    }
    assertTrue("Path traversal must throw PathSecurityException", blocked)

    val created = registry.filesystemService.writeFile(
      projectId = projectId,
      relativePath = "scripts/test_search.py",
      content = "print('EXECULAB_MARKER_42')\n",
      source = EventSource.UI,
    )
    assertEquals(1L, created.revision)

    val matches = registry.filesystemService.searchWorkspace(projectId, "EXECULAB_MARKER_42")
    assertTrue(matches.any { it.relativePath == "scripts/test_search.py" && it.lineNumber == 1 })

    registry.filesystemService.renamePath(projectId, "scripts/test_search.py", "scripts/renamed_search.py", EventSource.MCP)
    val movedText = registry.filesystemService.readFile(projectId, "scripts/renamed_search.py")
    assertTrue(movedText.contains("EXECULAB_MARKER_42"))

    val bundle = registry.projectService.exportProject(projectId)
    assertTrue(bundle.exists() && bundle.length() > 0L)
    val imported = registry.projectService.importProject(bundle, "Imported Lab", EventSource.UI)
    val importedText = registry.filesystemService.readFile(imported.id, "scripts/renamed_search.py")
    assertEquals(movedText, importedText)
  }

  @Test
  fun `model service distinguishes pte vs pytorch source and enforces optimistic revision conflict`() = runBlocking {
    val projectId = registry.stateRepository.activeProjectId.value!!
    val pyFile = File(context.cacheDir, "sample_model.py").apply {
      writeText("import torch\nclass Net(torch.nn.Module): pass\n")
    }
    val fakePte = File(context.cacheDir, "broken.pte").apply {
      writeBytes("NOT_A_VALID_PTE_HEADER".toByteArray())
    }
    val validLikePte = File(context.cacheDir, "valid_header.pte").apply {
      val bytes = ByteArray(128)
      "ET01_FLATBUFFER_STUB".toByteArray().copyInto(bytes, 0)
      writeBytes(bytes)
    }

    val binFile = File(context.cacheDir, "raw_weights.bin").apply {
      writeBytes("RAW_EXPERIMENTAL_BYTES".toByteArray())
    }
    val pyModel = registry.modelService.importModel(projectId, pyFile, "PyTorch Source Model", source = EventSource.UI)
    assertEquals(ModelFormat.PYTORCH_SOURCE.wireName, pyModel.format)
    assertEquals(ModelValidationStatus.UNSUPPORTED_FORMAT.name, pyModel.validationStatus)

    val brokenModel = registry.modelService.importModel(projectId, fakePte, "Broken PTE", source = EventSource.UI)
    assertEquals(ModelFormat.EXECUTORCH_PTE.wireName, brokenModel.format)
    assertEquals(ModelValidationStatus.INVALID_HEADER.name, brokenModel.validationStatus)

    val binModel = registry.modelService.importModel(projectId, binFile, "Raw Bin", source = EventSource.UI)
    assertEquals(ModelFormat.EXPERIMENTAL_BINARY.wireName, binModel.format)

    val pteModel = registry.modelService.importModel(projectId, validLikePte, "Valid Header PTE", source = EventSource.UI)
    assertEquals(ModelFormat.EXECUTORCH_PTE.wireName, pteModel.format)

    val updated = registry.modelService.updateModelConfiguration(
      modelId = pteModel.id,
      selectedBackend = BackendType.XNNPACK,
      expectedRevision = 1L,
      source = EventSource.MCP,
    )
    assertEquals(2L, updated.revision)
    assertEquals(BackendType.XNNPACK.wireName, updated.selectedBackend)

    var conflicted = false
    try {
      registry.modelService.updateModelConfiguration(
        modelId = pteModel.id,
        selectedBackend = BackendType.VULKAN,
        expectedRevision = 1L,
        source = EventSource.UI,
      )
    } catch (_: RevisionConflictException) {
      conflicted = true
    }
    assertTrue("Stale expectedRevision must throw RevisionConflictException", conflicted)
  }

  @Test
  fun `mcp server dispatches tools resources and reflects changes in shared state and event bus`() = runBlocking {
    val initResp = JSONObject(
      registry.mcpServer.handleJsonRpc("""{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}""")
    )
    assertEquals("2024-11-05", initResp.getJSONObject("result").getString("protocolVersion"))

    val toolsResp = JSONObject(
      registry.mcpServer.handleJsonRpc("""{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}""")
    )
    val tools = toolsResp.getJSONObject("result").getJSONArray("tools")
    val toolNames = (0 until tools.length()).map { tools.getJSONObject(it).getString("name") }.toSet()
    assertTrue(toolNames.contains("python.execute"))
    assertTrue(toolNames.contains("filesystem.write"))
    assertTrue(toolNames.contains("tensor.create"))
    assertTrue(toolNames.contains("app.get_state"))

    val projectId = registry.stateRepository.activeProjectId.value!!
    val writeCall = JSONObject().apply {
      put("jsonrpc", "2.0")
      put("id", 3)
      put("method", "tools/call")
      put("params", JSONObject().apply {
        put("name", "filesystem.write")
        put("arguments", JSONObject().apply {
          put("project_id", projectId)
          put("path", "scripts/from_mcp.py")
          put("content", "x = 7\n")
        })
      })
    }
    val writeResp = JSONObject(registry.mcpServer.handleJsonRpc(writeCall.toString()))
    assertFalse(writeResp.has("error"))
    assertEquals("x = 7\n", registry.filesystemService.readFile(projectId, "scripts/from_mcp.py"))

    // Verify shared UI state flow sees the file created via MCP
    val indexedFiles = registry.stateRepository.activeProjectFiles.first { list ->
      list.any { it.relativePath == "scripts/from_mcp.py" }
    }
    assertTrue(indexedFiles.any { it.relativePath == "scripts/from_mcp.py" && it.lastModifiedBy == "mcp" })

    // Verify tensor creation via MCP updates shared tensor state
    val tensorCall = JSONObject().apply {
      put("jsonrpc", "2.0")
      put("id", 4)
      put("method", "tools/call")
      put("params", JSONObject().apply {
        put("name", "tensor.create")
        put("arguments", JSONObject().apply {
          put("name", "mcp_vec")
          put("shape", JSONArray(listOf(4)))
          put("dtype", "float32")
          put("values", JSONArray(listOf(1.0, 2.0, 3.0, 4.0)))
        })
      })
    }
    val tensorResp = JSONObject(registry.mcpServer.handleJsonRpc(tensorCall.toString()))
    assertFalse(tensorResp.has("error"))
    val createdId = tensorResp.getJSONObject("result").getJSONObject("structuredContent").getString("id")
    assertNotNull(registry.tensorService.getTensor(createdId))

    // Verify capability gate disables python tools when toggled off in SecurityService
    registry.securityService.updatePolicy(EventSource.UI) { it.copy(mcpPythonEnabled = false) }
    val gatedCall = JSONObject().apply {
      put("jsonrpc", "2.0")
      put("id", 5)
      put("method", "tools/call")
      put("params", JSONObject().apply {
        put("name", "python.execute")
        put("arguments", JSONObject().put("code", "print(1)"))
      })
    }
    val gatedResp = JSONObject(registry.mcpServer.handleJsonRpc(gatedCall.toString()))
    assertTrue(gatedResp.has("error"))
    assertEquals(-32001, gatedResp.getJSONObject("error").getInt("code"))

    // Verify resource read
    val resRead = JSONObject(
      registry.mcpServer.handleJsonRpc("""{"jsonrpc":"2.0","id":6,"method":"resources/read","params":{"uri":"execlab://app/status"}}""")
    )
    val resText = resRead.getJSONObject("result").getJSONArray("contents").getJSONObject(0).getString("text")
    assertTrue(JSONObject(resText).has("active_project_id"))
  }

  @Test
  fun `project duplicate, model schema config, and input preprocessor work accurately`() = runBlocking {
    val projectId = registry.stateRepository.activeProjectId.value!!
    registry.filesystemService.writeFile(projectId, "scripts/custom.py", "print('hello_dup')\n", EventSource.UI)
    val dup = registry.projectService.duplicateProject(projectId, "Duplicated Lab", EventSource.UI)
    assertEquals("Duplicated Lab", dup.name)
    assertEquals("print('hello_dup')\n", registry.filesystemService.readFile(dup.id, "scripts/custom.py"))

    val pteFile = File(context.cacheDir, "schema_test.pte").apply {
      val bytes = ByteArray(128)
      "ET01_STUB".toByteArray().copyInto(bytes, 0)
      writeBytes(bytes)
    }
    val model = registry.modelService.importModel(dup.id, pteFile, "ClassifierNet", source = EventSource.UI)
    val metaBefore = com.example.execlab.model.registry.ModelSchemaCodec.parseExportMeta(model.exportMetadataJson)
    assertEquals("unavailable", metaBefore.schemaSource)

    val updatedModel = registry.modelService.updateModelSchema(
      modelId = model.id,
      category = com.example.execlab.model.registry.ModelCategory.CLASSIFIER,
      inputSchemas = listOf(
        com.example.execlab.model.registry.ModelInputFieldSchema(
          name = "features",
          role = com.example.execlab.model.registry.InputRole.ARRAY,
          dtype = TensorDtype.FLOAT32,
          shape = listOf(1L, 4L),
        ),
        com.example.execlab.model.registry.ModelInputFieldSchema(
          name = "prompt",
          role = com.example.execlab.model.registry.InputRole.TEXT,
          dtype = TensorDtype.INT64,
          shape = listOf(1L, 8L),
        ),
      ),
      outputSchemas = listOf(
        com.example.execlab.model.registry.ModelOutputFieldSchema(
          name = "logits",
          role = "logits",
          dtype = TensorDtype.FLOAT32,
          shape = listOf(1L, 3L),
          labels = listOf("cat", "dog", "bird"),
        )
      ),
      source = EventSource.UI,
    )
    val metaAfter = com.example.execlab.model.registry.ModelSchemaCodec.parseExportMeta(updatedModel.exportMetadataJson)
    assertEquals("configured", metaAfter.schemaSource)
    assertEquals(com.example.execlab.model.registry.ModelCategory.CLASSIFIER, metaAfter.category)

    val textSpec = com.example.execlab.model.registry.InputPreprocessor.buildTextSpec(
      com.example.execlab.model.registry.ModelInputFieldSchema("prompt", com.example.execlab.model.registry.InputRole.TEXT, TensorDtype.INT64, listOf(1L, 8L)),
      "hello mobile ai",
    )
    assertEquals(listOf(1L, 8L), textSpec.shape)
    val topK = com.example.execlab.model.registry.InputPreprocessor.postprocessTopK(
      listOf(0.2, 2.5, -0.5),
      listOf("cat", "dog", "bird"),
      topK = 2,
    )
    assertEquals("dog", topK.first().first)
    assertTrue(topK.first().second > 0.8)
  }

  @Test
  fun `dataset service supports csv jsonl txt editing search filtering column roles split and sampling`() = runBlocking {
    val projectId = registry.stateRepository.activeProjectId.value!!
    val ds = registry.datasetService.createDatasetFromSpec(
      projectId = projectId,
      name = "iris_mini",
      format = "jsonl",
      headers = listOf("f1", "f2", "label"),
      rows = listOf(
        listOf("1.0", "2.0", "alpha"),
        listOf("3.0", "4.0", "beta"),
        listOf("5.0", "6.0", "alpha"),
      ),
      source = EventSource.UI,
    )
    assertEquals(3L, ds.rowCount)
    assertEquals("jsonl", ds.format)

    val filtered = registry.datasetService.previewDataset(ds.id, searchQuery = "beta")
    assertEquals(1L, filtered.filteredRows)
    assertEquals("beta", filtered.rows.first()[2])

    val edited = registry.datasetService.updateDatasetRows(
      datasetId = ds.id,
      headers = listOf("f1", "f2", "label"),
      rows = listOf(
        listOf("1.0", "2.0", "alpha"),
        listOf("3.0", "4.0", "beta"),
        listOf("5.0", "6.0", "alpha"),
        listOf("7.0", "8.0", "gamma"),
      ),
      source = EventSource.MCP,
    )
    assertEquals(2L, edited.revision)
    assertEquals(4L, edited.rowCount)

    val configured = registry.datasetService.updateColumnConfig(ds.id, listOf("f1", "f2"), "label", EventSource.UI)
    assertTrue(configured.summaryJson.contains("\"label_column\":\"label\""))

    val sampled = registry.datasetService.transformDataset(ds.id, "sample", 2, EventSource.UI)
    assertEquals(2L, sampled.rowCount)
  }

  @Test
  fun `experiment service tracks parameters dataset logs runtime info and compares two runs`() = runBlocking {
    val projectId = registry.stateRepository.activeProjectId.value!!
    val ds = registry.datasetService.createCsvDatasetFromRows(
      projectId = projectId,
      name = "eval_data",
      headers = listOf("x", "y"),
      rows = listOf(listOf("1.0", "0"), listOf("2.0", "1")),
      source = EventSource.UI,
    )
    val expA = registry.experimentService.createExperiment(
      projectId = projectId,
      name = "baseline_cpu",
      datasetId = ds.id,
      scriptPath = "scripts/numpy_diagnostic.py",
      backendRequested = "cpu_ref",
      backendActual = "Portable CPU",
      latencyMs = 24.0,
      parametersJson = """{"batch":4}""",
      metricsJson = """{"accuracy":0.85,"latency_ms":24.0}""",
      logsText = "Run A completed cleanly",
      source = EventSource.UI,
    )
    val expB = registry.experimentService.createExperiment(
      projectId = projectId,
      name = "xnnpack_tuned",
      datasetId = ds.id,
      scriptPath = "scripts/numpy_diagnostic.py",
      backendRequested = "xnnpack",
      backendActual = "XNNPACK CPU",
      latencyMs = 12.0,
      parametersJson = """{"batch":8}""",
      metricsJson = """{"accuracy":0.91,"latency_ms":12.0}""",
      logsText = "Run B completed cleanly",
      source = EventSource.PYTHON,
    )
    val cmp = registry.experimentService.compareExperiments(expA, expB)
    assertEquals(12.0, cmp.getDouble("latency_delta_ms"), 1e-6)
    assertEquals(2.0, cmp.getDouble("speedup_factor"), 1e-6)
    assertTrue(cmp.getJSONObject("metric_diffs").has("accuracy"))

    val exported = registry.experimentService.exportExperiment(expB.id, "outputs/exp_b.json", EventSource.UI)
    assertEquals("outputs/exp_b.json", exported)
    val exportedJson = JSONObject(registry.filesystemService.readFile(projectId, "outputs/exp_b.json"))
    assertEquals(ds.id, exportedJson.getString("dataset_id"))
    assertEquals("Run B completed cleanly", exportedJson.getString("logs"))
  }

  @Test
  fun `mcp full parity tools and live sse http transport function end to end`() = runBlocking {
    val toolsResp = JSONObject(
      registry.mcpServer.handleJsonRpc("""{"jsonrpc":"2.0","id":10,"method":"tools/list","params":{}}""")
    )
    val toolNames = (0 until toolsResp.getJSONObject("result").getJSONArray("tools").length())
      .map { toolsResp.getJSONObject("result").getJSONArray("tools").getJSONObject(it).getString("name") }
      .toSet()

    val requiredNewTools = listOf(
      "project.open", "project.get_state",
      "inference.prepare", "inference.run_batch", "inference.get_result", "inference.inspect_output",
      "dataset.create", "dataset.read", "dataset.write",
      "experiment.run", "experiment.inspect",
      "hardware.get_backends", "hardware.get_runtime_info",
      "app.get_jobs", "app.get_logs",
    )
    requiredNewTools.forEach { expected ->
      assertTrue("Missing MCP tool: $expected", toolNames.contains(expected))
    }

    // Invoke dataset.create -> dataset.read -> dataset.write -> experiment.run -> experiment.inspect via MCP
    val dsCreate = JSONObject(
      registry.mcpServer.handleJsonRpc(
        """{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"dataset.create","arguments":{"name":"mcp_ds","format":"csv","headers":["x","y"],"rows":[["1","2"],["3","4"]]}}}"""
      )
    )
    assertFalse(dsCreate.has("error"))
    val dsId = dsCreate.getJSONObject("result").getJSONObject("structuredContent").getString("id")

    val dsWrite = JSONObject(
      registry.mcpServer.handleJsonRpc(
        """{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"dataset.write","arguments":{"dataset_id":"$dsId","headers":["x","y"],"rows":[["10","20"]]}}}"""
      )
    )
    assertEquals(1, dsWrite.getJSONObject("result").getJSONObject("structuredContent").getInt("rows"))
    assertEquals(2L, dsWrite.getJSONObject("result").getJSONObject("structuredContent").getLong("revision"))

    val expRun = JSONObject(
      registry.mcpServer.handleJsonRpc(
        """{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"experiment.run","arguments":{"name":"mcp_exp","dataset_id":"$dsId","parameters":{"lr":0.01},"metrics":{"loss":0.12}}}}"""
      )
    )
    val expId = expRun.getJSONObject("result").getJSONObject("structuredContent").getString("id")

    val expInspect = JSONObject(
      registry.mcpServer.handleJsonRpc(
        """{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"experiment.inspect","arguments":{"experiment_id":"$expId"}}}"""
      )
    )
    assertEquals(dsId, expInspect.getJSONObject("result").getJSONObject("structuredContent").getString("dataset_id"))

    // Start real HTTP/SSE transport on ephemeral port and verify /health, POST /mcp, and GET /sse live event stream
    registry.securityService.updatePolicy(EventSource.UI) { it.copy(mcpPort = 0) }
    registry.mcpTransport.start()
    try {
      val port = registry.stateRepository.mcpServerState.value.port
      assertTrue("Server port must be bound > 0", port > 0)

      val healthConn = java.net.URL("http://127.0.0.1:$port/health").openConnection() as java.net.HttpURLConnection
      assertEquals(200, healthConn.responseCode)
      val healthJson = JSONObject(healthConn.inputStream.bufferedReader().readText())
      assertEquals("ok", healthJson.getString("status"))
      healthConn.disconnect()

      val sseConn = (java.net.URL("http://127.0.0.1:$port/sse").openConnection() as java.net.HttpURLConnection).apply {
        readTimeout = 4000
      }
      assertEquals(200, sseConn.responseCode)
      val reader = sseConn.inputStream.bufferedReader()
      assertEquals("event: endpoint", reader.readLine())
      assertEquals("data: /mcp", reader.readLine())
      assertEquals("", reader.readLine())

      // Emit an app event and verify SSE pushes notification frame live!
      registry.eventBus.emit(
        type = com.example.execlab.core.common.EventType.PYTHON_OUTPUT_RECEIVED,
        source = EventSource.PYTHON,
        summary = "SSE_LIVE_TEST_PING",
      )
      val notifEventLine = reader.readLine()
      val notifDataLine = reader.readLine()
      assertEquals("event: notification", notifEventLine)
      assertTrue("SSE payload should contain SSE_LIVE_TEST_PING", notifDataLine.contains("SSE_LIVE_TEST_PING"))
      sseConn.disconnect()
    } finally {
      registry.mcpTransport.stop()
    }
  }
}
