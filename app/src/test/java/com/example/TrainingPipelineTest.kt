package com.example

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.example.execlab.app.ApplicationServiceRegistry
import com.example.execlab.core.common.BackendType
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.ModelFormat
import com.example.execlab.core.common.TensorDtype
import com.example.execlab.executorch.runtime.ExecuTorchInputSpec
import com.example.execlab.model.tensor.NpyCodec
import com.example.execlab.training.ExportInputSpec
import com.example.execlab.training.NativeTrainingEngine
import com.example.execlab.training.SplitConfig
import com.example.execlab.training.TrainingHyperparams
import com.example.execlab.training.TrainingJsonCodec
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.net.ServerSocket
import kotlin.concurrent.thread

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class TrainingPipelineTest {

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

  private suspend fun createLinearlySeparableDataset(projectId: String, name: String = "sensor_tri_class"): String {
    val rows = mutableListOf<List<String>>()
    for (i in 0 until 60) {
      val cls = i % 3
      val f0 = when (cls) {
        0 -> -2.0 + (i % 5) * 0.1
        1 -> 0.0 + (i % 5) * 0.1
        else -> 2.0 + (i % 5) * 0.1
      }
      val f1 = when (cls) {
        0 -> -1.5 + (i % 4) * 0.1
        1 -> 2.0 + (i % 4) * 0.1
        else -> -1.0 + (i % 4) * 0.1
      }
      val f2 = (cls - 1) * 1.2 + (i % 3) * 0.05
      val f3 = (i % 7) * 0.05 - 0.15
      rows.add(listOf("%.4f".format(f0), "%.4f".format(f1), "%.4f".format(f2), "%.4f".format(f3), "class_$cls"))
    }
    val ds = registry.datasetService.createDatasetFromSpec(
      projectId = projectId,
      name = name,
      format = "csv",
      headers = listOf("f0", "f1", "f2", "f3", "label"),
      rows = rows,
      source = EventSource.UI,
    )
    return ds.id
  }

  private fun callMcpTool(name: String, arguments: JSONObject = JSONObject(), id: Int = 1): JSONObject {
    val req = JSONObject().apply {
      put("jsonrpc", "2.0")
      put("id", id)
      put("method", "tools/call")
      put("params", JSONObject().apply {
        put("name", name)
        put("arguments", arguments)
      })
    }
    val respStr = runBlocking { registry.mcpServer.handleJsonRpc(req.toString()) }
    val resp = JSONObject(respStr)
    assertFalse("MCP error on $name: $respStr", resp.has("error"))
    val text = resp.getJSONObject("result").getJSONArray("content").getJSONObject(0).getString("text")
    return JSONObject(text)
  }

  @Test
  fun `end to end training checkpoint evaluation local export bundle and inference succeed`() = runBlocking {
    val projectId = registry.stateRepository.activeProjectId.value!!
    val datasetId = createLinearlySeparableDataset(projectId)

    // 1. Create trainable MLP classifier
    val model = registry.trainingService.createTrainingModel(
      projectId = projectId,
      name = "SensorMlpNet",
      framework = "native_kotlin_mlp",
      architectureType = "mlp_classifier",
      inputDim = 4,
      outputDim = 3,
      layers = TrainingJsonCodec.buildDefaultLayers("mlp_classifier", 4, 3, listOf(12, 8), "relu"),
      lossFunction = "cross_entropy",
      optimizerType = "adam",
      source = EventSource.UI,
    )
    assertEquals("DRAFT", model.status)
    assertTrue(model.parameterCount > 0L)

    // 2. Execute real gradient-descent training
    val job = registry.trainingService.startTraining(
      projectId = projectId,
      trainingModelId = model.id,
      datasetId = datasetId,
      featureColumns = listOf("f0", "f1", "f2", "f3"),
      labelColumn = "label",
      splitConfig = SplitConfig(0.7, 0.15, 0.15),
      hyperparams = TrainingHyperparams(
        batchSize = 8,
        epochs = 35,
        learningRate = 0.03,
        optimizer = "adam",
        lossFunction = "cross_entropy",
        seed = 42L,
        shuffle = true,
        validationFrequency = 1,
        checkpointFrequency = 10,
      ),
      enginePath = "native_kotlin",
      waitForCompletion = true,
      source = EventSource.UI,
    )

    assertEquals("COMPLETED", job.status)
    assertEquals(35, job.currentEpoch)
    val history = TrainingJsonCodec.parseMetricsHistory(job.metricsHistoryJson)
    assertEquals(35, history.size)
    assertTrue("Expected training loss to decrease: first=${history.first().trainLoss}, last=${history.last().trainLoss}", history.last().trainLoss < history.first().trainLoss)
    assertTrue("Expected high accuracy on separable dataset, got ${job.valAccuracy}", job.valAccuracy >= 0.8)

    // Verify model status updated to TRAINED & checkpoints saved (not confused with .pte)
    val updatedModel = registry.trainingService.getModel(model.id)!!
    assertEquals("TRAINED", updatedModel.status)
    assertNotNull(updatedModel.latestCheckpointId)

    val checkpoints = registry.trainingService.listCheckpoints(model.id)
    assertTrue("Expected >= 2 checkpoints", checkpoints.size >= 2)
    val ckptFile = File(checkpoints.first().weightsFilePath)
    assertTrue(ckptFile.exists())
    val decodedCkpt = NativeTrainingEngine.decodeCheckpointJson(ckptFile.readText())
    assertTrue(decodedCkpt.layers.any { layer -> layer.weights.any { w -> kotlin.math.abs(w) > 1e-4 } })

    // 3. Evaluate on held-out test split
    val evalResult = registry.trainingService.evaluateModel(
      trainingModelId = model.id,
      checkpointId = updatedModel.latestCheckpointId,
      datasetId = datasetId,
      splitName = "test",
      source = EventSource.UI,
    )
    assertTrue(evalResult.sampleCount >= 6)
    assertTrue(evalResult.accuracy >= 0.75)

    // 4. Save manual checkpoint & load checkpoint
    val manualCkpt = registry.trainingService.saveManualCheckpoint(model.id, job.id, EventSource.UI)
    val loadedCkpt = registry.trainingService.loadCheckpoint(manualCkpt.id, EventSource.UI)
    assertEquals(35, loadedCkpt.epoch)

    // 5. Run 10-stage local export pipeline (verified trained bundle + host AOT torch.export script)
    val exportRes = registry.modelExportService.exportTrainedModel(
      trainingModelId = model.id,
      checkpointId = manualCkpt.id,
      inputSpec = ExportInputSpec(inputName = "features", dtype = "float32", shape = listOf(1L, 4L), targetBackend = "xnnpack"),
      registerInLibrary = true,
      source = EventSource.UI,
    )
    assertEquals("bundle", exportRes.artifactFormat)
    assertEquals(10, exportRes.stages.size)
    assertTrue(File(exportRes.artifactPath).exists())
    val aotScriptText = registry.filesystemService.readFile(projectId, exportRes.hostAotScriptPath)
    assertTrue(aotScriptText.contains("torch.export.export"))
    assertTrue(aotScriptText.contains("to_edge_transform_and_lower"))

    val exportedTrainingModel = registry.trainingService.getModel(model.id)!!
    assertEquals("EXPORTED", exportedTrainingModel.status)
    assertEquals(exportRes.registeredModelId, exportedTrainingModel.exportedPteModelId)

    // Verify clean distinction between checkpoint file and registered inference model
    val importedModel = registry.modelService.getModel(exportRes.registeredModelId)!!
    assertEquals(ModelFormat.MODEL_BUNDLE.wireName, importedModel.format)
    assertNotEquals(manualCkpt.weightsFilePath, importedModel.artifactPath)

    // 6. Execute real inference against the newly trained & exported model!
    val sample0 = ExecuTorchInputSpec(
      name = "features",
      dtype = TensorDtype.FLOAT32,
      shape = listOf(1L, 4L),
      rawLittleEndianBytes = NpyCodec.floatsToBytes(floatArrayOf(-1.9f, -1.4f, -1.2f, 0.0f)),
    )
    val sample2 = ExecuTorchInputSpec(
      name = "features",
      dtype = TensorDtype.FLOAT32,
      shape = listOf(1L, 4L),
      rawLittleEndianBytes = NpyCodec.floatsToBytes(floatArrayOf(2.1f, -0.9f, 1.2f, 0.05f)),
    )
    val inf0 = registry.inferenceService.runInference(importedModel.id, "forward", BackendType.CPU_REFERENCE, listOf(sample0), false, source = EventSource.UI)
    val inf2 = registry.inferenceService.runInference(importedModel.id, "forward", BackendType.CPU_REFERENCE, listOf(sample2), false, source = EventSource.UI)
    assertTrue(inf0.actualBackend.contains("ExecuLab Trained Runtime"))
    val logits0 = NpyCodec.bytesToFloats(NpyCodec.decode(File(inf0.outputs.first().tensorEntity!!.dataFilePath).readBytes()).rawLittleEndianBytes, TensorDtype.FLOAT32)
    val logits2 = NpyCodec.bytesToFloats(NpyCodec.decode(File(inf2.outputs.first().tensorEntity!!.dataFilePath).readBytes()).rawLittleEndianBytes, TensorDtype.FLOAT32)
    val argmax0 = logits0.indices.maxByOrNull { logits0[it] }
    val argmax2 = logits2.indices.maxByOrNull { logits2[it] }
    assertEquals("Sample0 should predict class 0", 0, argmax0)
    assertEquals("Sample2 should predict class 2", 2, argmax2)
  }

  @Test
  fun `mcp training tools execute full lifecycle and support remote pte exporter`() = runBlocking {
    val projectId = registry.stateRepository.activeProjectId.value!!
    val datasetId = createLinearlySeparableDataset(projectId, "mcp_train_ds")

    // Invoke all 14 training.* MCP tools
    val created = callMcpTool(
      "training.create_model",
      JSONObject().apply {
        put("project_id", projectId)
        put("name", "McpRegressorNet")
        put("framework", "native_kotlin_mlp")
        put("architecture_type", "mlp_regressor")
        put("input_dim", 4)
        put("output_dim", 1)
        put("hidden_units", JSONArray(listOf(8)))
        put("loss_function", "mse")
        put("optimizer", "adam")
      },
      id = 10,
    )
    val modelId = created.getString("id")

    val listedModels = callMcpTool("training.list_models", id = 11)
    assertTrue(listedModels.getJSONArray("training_models").toString().contains(modelId))

    // Configure regression pipeline (create synthetic numeric regression column via f0..f2 -> f3 or label via dataset)
    val regRows = (0 until 30).map { i ->
      val x0 = i * 0.1
      val x1 = (i % 5) * 0.2
      val y = 2.0 * x0 - 1.0 * x1 + 0.5
      listOf("%.3f".format(x0), "%.3f".format(x1), "%.3f".format(y))
    }
    val regDs = registry.datasetService.createDatasetFromSpec(
      projectId = projectId,
      name = "linear_reg_ds",
      format = "csv",
      headers = listOf("x0", "x1", "target"),
      rows = regRows,
      source = EventSource.MCP,
    )
    // Adjust model input_dim=2 via fresh regressor model
    val regModel = callMcpTool(
      "training.create_model",
      JSONObject().apply {
        put("project_id", projectId)
        put("name", "LinearFitNet")
        put("architecture_type", "mlp_regressor")
        put("input_dim", 2)
        put("output_dim", 1)
        put("hidden_units", JSONArray(listOf(8)))
        put("loss_function", "mse")
      },
      id = 12,
    )
    val regModelId = regModel.getString("id")

    val configured = callMcpTool(
      "training.configure",
      JSONObject().apply {
        put("project_id", projectId)
        put("training_model_id", regModelId)
        put("dataset_id", regDs.id)
        put("feature_columns", JSONArray(listOf("x0", "x1")))
        put("label_column", "target")
        put("epochs", 25)
        put("batch_size", 6)
        put("learning_rate", 0.03)
      },
      id = 13,
    )
    val jobId = configured.getString("id")
    assertEquals("QUEUED", configured.getString("status"))

    val started = callMcpTool(
      "training.start",
      JSONObject().apply {
        put("job_id", jobId)
        put("wait", true)
      },
      id = 14,
    )
    assertEquals("COMPLETED", started.getString("status"))

    val statusRes = callMcpTool("training.get_status", JSONObject().put("job_id", jobId), id = 15)
    assertEquals("COMPLETED", statusRes.getString("status"))

    val metricsRes = callMcpTool("training.get_metrics", JSONObject().put("job_id", jobId), id = 16)
    assertEquals(25, metricsRes.getJSONArray("history").length())

    val logsRes = callMcpTool("training.get_logs", JSONObject().put("job_id", jobId), id = 17)
    assertTrue(logsRes.getString("logs").contains("Training complete"))

    val jobsList = callMcpTool("training.list_jobs", id = 18)
    assertTrue(jobsList.getJSONArray("training_jobs").length() >= 1)

    val savedCkpt = callMcpTool("training.save_checkpoint", JSONObject().put("training_model_id", regModelId).put("job_id", jobId), id = 19)
    val ckptId = savedCkpt.getString("id")

    val ckptsList = callMcpTool("training.list_checkpoints", JSONObject().put("training_model_id", regModelId), id = 20)
    assertTrue(ckptsList.getJSONArray("checkpoints").length() >= 1)

    val loaded = callMcpTool("training.load_checkpoint", JSONObject().put("checkpoint_id", ckptId), id = 21)
    assertTrue(loaded.getBoolean("loaded"))

    val evalRes = callMcpTool("training.evaluate", JSONObject().put("training_model_id", regModelId).put("split", "test"), id = 22)
    assertTrue(evalRes.getInt("sample_count") > 0)

    // Test training.stop idempotency
    val stopRes = callMcpTool("training.stop", JSONObject().put("job_id", jobId), id = 23)
    assertFalse(stopRes.getBoolean("stopped"))

    // Test remote .pte exporter HTTP endpoint via local ServerSocket returning ET12 binary fixture
    val serverSocket = ServerSocket(0)
    val port = serverSocket.localPort
    val pteBytes = ByteArray(128).also { "ET12_REMOTE_PTE_TEST".toByteArray().copyInto(it, 0) }
    val serverThread = thread(start = true) {
      serverSocket.use { srv ->
        val sock = srv.accept()
        sock.use { s ->
          val reader = BufferedReader(InputStreamReader(s.getInputStream()))
          var contentLength = 0
          while (true) {
            val line = reader.readLine() ?: break
            if (line.isEmpty()) break
            if (line.lowercase().startsWith("content-length:")) {
              contentLength = line.substringAfter(":").trim().toIntOrNull() ?: 0
            }
          }
          if (contentLength > 0) {
            val buf = CharArray(contentLength)
            reader.read(buf, 0, contentLength)
          }
          val header = "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: ${pteBytes.size}\r\nConnection: close\r\n\r\n"
          val out = s.getOutputStream()
          out.write(header.toByteArray())
          out.write(pteBytes)
          out.flush()
        }
      }
    }

    val exportedPte = callMcpTool(
      "training.export_model",
      JSONObject().apply {
        put("training_model_id", regModelId)
        put("checkpoint_id", ckptId)
        put("shape", JSONArray(listOf(1, 2)))
        put("remote_exporter_url", "http://127.0.0.1:$port/export_pte")
        put("register", true)
      },
      id = 24,
    )
    serverThread.join(3000)
    assertEquals("pte", exportedPte.getString("artifact_format"))
    val registeredModel = registry.modelService.getModel(exportedPte.getString("registered_model_id"))!!
    assertEquals(ModelFormat.EXECUTORCH_PTE.wireName, registeredModel.format)
    assertTrue(File(exportedPte.getString("artifact_path")).exists())

    // Verify MCP training resources
    val modelsRes = JSONObject(
      registry.mcpServer.handleJsonRpc("""{"jsonrpc":"2.0","id":25,"method":"resources/read","params":{"uri":"execlab://training/models"}}""")
    )
    assertTrue(modelsRes.getJSONObject("result").getJSONArray("contents").getJSONObject(0).getString("text").contains("LinearFitNet"))
  }
}
