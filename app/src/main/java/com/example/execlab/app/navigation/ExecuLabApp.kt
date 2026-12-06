package com.example.execlab.app.navigation

import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Apps
import androidx.compose.material.icons.filled.Code
import androidx.compose.material.icons.filled.Dataset
import androidx.compose.material.icons.filled.DeveloperBoard
import androidx.compose.material.icons.filled.Folder
import androidx.compose.material.icons.filled.Home
import androidx.compose.material.icons.filled.Hub
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.ModelTraining
import androidx.compose.material.icons.filled.PlayCircle
import androidx.compose.material.icons.filled.Science
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.outlined.Apps
import androidx.compose.material.icons.outlined.Code
import androidx.compose.material.icons.outlined.Dataset
import androidx.compose.material.icons.outlined.DeveloperBoard
import androidx.compose.material.icons.outlined.Folder
import androidx.compose.material.icons.outlined.Home
import androidx.compose.material.icons.outlined.Hub
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.ModelTraining
import androidx.compose.material.icons.outlined.PlayCircle
import androidx.compose.material.icons.outlined.Science
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.example.execlab.feature.datasets.DatasetsScreen
import com.example.execlab.feature.experiments.ExperimentsScreen
import com.example.execlab.feature.hardware.HardwareScreen
import com.example.execlab.feature.home.HomeScreen
import com.example.execlab.feature.inference.InferenceScreen
import com.example.execlab.feature.mcp.McpScreen
import com.example.execlab.feature.models.ModelsScreen
import com.example.execlab.feature.python.PythonIdeScreen
import com.example.execlab.feature.settings.SettingsScreen
import com.example.execlab.feature.training.TrainingScreen
import com.example.execlab.feature.workspace.ExecuLabViewModel
import com.example.execlab.feature.workspace.StatusPill
import com.example.execlab.feature.workspace.SyncBanner
import com.example.execlab.feature.workspace.WorkspaceScreen
import com.example.execlab.runtime.VulkanSlidingPanel
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

data class ExecuLabNavDestination(
  val route: String,
  val label: String,
  val selectedIcon: ImageVector,
  val unselectedIcon: ImageVector,
)

val PRIMARY_PHONE_DESTINATIONS = listOf(
  ExecuLabNavDestination("home", "Home", Icons.Filled.Home, Icons.Outlined.Home),
  ExecuLabNavDestination("workspace", "Workspace", Icons.Filled.Folder, Icons.Outlined.Folder),
  ExecuLabNavDestination("models", "Models", Icons.Filled.Memory, Icons.Outlined.Memory),
  ExecuLabNavDestination("python", "Python", Icons.Filled.Code, Icons.Outlined.Code),
  ExecuLabNavDestination("more", "More", Icons.Filled.Apps, Icons.Outlined.Apps),
)

val ALL_RAIL_DESTINATIONS = listOf(
  ExecuLabNavDestination("home", "Home", Icons.Filled.Home, Icons.Outlined.Home),
  ExecuLabNavDestination("workspace", "Workspace", Icons.Filled.Folder, Icons.Outlined.Folder),
  ExecuLabNavDestination("models", "Models", Icons.Filled.Memory, Icons.Outlined.Memory),
  ExecuLabNavDestination("training", "Training", Icons.Filled.ModelTraining, Icons.Outlined.ModelTraining),
  ExecuLabNavDestination("python", "Python", Icons.Filled.Code, Icons.Outlined.Code),
  ExecuLabNavDestination("inference", "Inference", Icons.Filled.PlayCircle, Icons.Outlined.PlayCircle),
  ExecuLabNavDestination("datasets", "Datasets", Icons.Filled.Dataset, Icons.Outlined.Dataset),
  ExecuLabNavDestination("experiments", "Experiments", Icons.Filled.Science, Icons.Outlined.Science),
  ExecuLabNavDestination("hardware", "Hardware", Icons.Filled.DeveloperBoard, Icons.Outlined.DeveloperBoard),
  ExecuLabNavDestination("mcp", "MCP", Icons.Filled.Hub, Icons.Outlined.Hub),
  ExecuLabNavDestination("settings", "Settings", Icons.Filled.Settings, Icons.Outlined.Settings),
)

private val MORE_ROUTES = setOf("more", "training", "inference", "datasets", "experiments", "hardware", "mcp", "settings")

@Composable
fun ExecuLabApp(viewModel: ExecuLabViewModel = viewModel()) {
  val navController = rememberNavController()
  val backStackEntry by navController.currentBackStackEntryAsState()
  val currentRoute = backStackEntry?.destination?.route ?: "home"

  val projects by viewModel.projects.collectAsStateWithLifecycle()
  val activeProjectId by viewModel.activeProjectId.collectAsStateWithLifecycle()
  val syncBadge by viewModel.externalSyncBadge.collectAsStateWithLifecycle()
  val statusMessage by viewModel.statusMessage.collectAsStateWithLifecycle()
  val activeOperation by viewModel.activeOperation.collectAsStateWithLifecycle()
  val mcpState by viewModel.mcpServerState.collectAsStateWithLifecycle()
  val runtimeStatus by viewModel.runtimeStatus.collectAsStateWithLifecycle()
  val vulkanEnabled by viewModel.vulkanEnabled.collectAsStateWithLifecycle()
  val hardwareProfile by viewModel.hardwareProfile.collectAsStateWithLifecycle()
  var showVulkanPanel by remember { mutableStateOf(false) }

  val activeProject = projects.firstOrNull { it.id == activeProjectId }

  val snackbarHostState = remember { SnackbarHostState() }
  LaunchedEffect(statusMessage) {
    val msg = statusMessage
    if (!msg.isNullOrBlank()) {
      snackbarHostState.showSnackbar(msg)
      viewModel.clearStatusMessage()
    }
  }

  val modelPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
    if (uri != null) viewModel.importModelFromUri(uri)
  }
  val datasetPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
    if (uri != null) viewModel.importDatasetFromUri(uri)
  }

  fun navigateTo(route: String) {
    if (route != currentRoute) {
      navController.navigate(route) {
        popUpTo("home") { saveState = true }
        launchSingleTop = true
        restoreState = true
      }
    }
  }

  BoxWithConstraints(
    modifier = Modifier
      .fillMaxSize()
      .background(MaterialTheme.colorScheme.background),
  ) {
    val useRail = maxWidth >= 600.dp

    Scaffold(
      contentWindowInsets = WindowInsets.safeDrawing,
      snackbarHost = { SnackbarHost(snackbarHostState) },
      bottomBar = {
        if (!useRail) {
          NavigationBar(
            modifier = Modifier.navigationBarsPadding(),
            containerColor = MaterialTheme.colorScheme.surface,
          ) {
            PRIMARY_PHONE_DESTINATIONS.forEach { dest ->
              val selected = if (dest.route == "more") currentRoute in MORE_ROUTES else currentRoute == dest.route
              NavigationBarItem(
                selected = selected,
                onClick = { navigateTo(dest.route) },
                icon = {
                  Icon(
                    imageVector = if (selected) dest.selectedIcon else dest.unselectedIcon,
                    contentDescription = dest.label,
                  )
                },
                label = { Text(dest.label, style = MaterialTheme.typography.labelSmall) },
                modifier = Modifier.testTag("nav_${dest.route}"),
              )
            }
          }
        }
      },
    ) { innerPadding ->
      Row(
        modifier = Modifier
          .fillMaxSize()
          .padding(innerPadding),
      ) {
        if (useRail) {
          NavigationRail(
            modifier = Modifier
              .fillMaxHeight()
              .statusBarsPadding()
              .verticalScroll(rememberScrollState()),
            containerColor = MaterialTheme.colorScheme.surface,
          ) {
            ALL_RAIL_DESTINATIONS.forEach { dest ->
              val selected = currentRoute == dest.route
              NavigationRailItem(
                selected = selected,
                onClick = { navigateTo(dest.route) },
                icon = {
                  Icon(
                    imageVector = if (selected) dest.selectedIcon else dest.unselectedIcon,
                    contentDescription = dest.label,
                  )
                },
                label = { Text(dest.label, style = MaterialTheme.typography.labelSmall) },
                modifier = Modifier.testTag("rail_${dest.route}"),
              )
            }
          }
        }

        Column(modifier = Modifier.weight(1f).fillMaxHeight()) {
          Column(
            modifier = Modifier
              .fillMaxWidth()
              .background(MaterialTheme.colorScheme.surface)
              .padding(horizontal = 12.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
          ) {
            Row(
              modifier = Modifier.fillMaxWidth(),
              horizontalArrangement = Arrangement.SpaceBetween,
              verticalAlignment = Alignment.CenterVertically,
            ) {
              Column(modifier = Modifier.weight(1f)) {
                Text(
                  "ExecuLab X",
                  style = MaterialTheme.typography.titleMedium,
                  color = MaterialTheme.colorScheme.onSurface,
                )
                activeProject?.let { proj ->
                  Text(
                    proj.name,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                  )
                }
              }
              Row(horizontalArrangement = Arrangement.spacedBy(5.dp)) {
                StatusPill(
                  label = if (vulkanEnabled) "VK ON" else "XNNPACK",
                  color = if (vulkanEnabled) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.tertiary,
                  onClick = { showVulkanPanel = true },
                  modifier = Modifier.testTag("vulkan_panel_toggle"),
                )
                StatusPill(
                  label = "Train",
                  color = MaterialTheme.colorScheme.primary,
                  onClick = { navigateTo("training") },
                  modifier = Modifier.testTag("top_training_pill"),
                )
                StatusPill(
                  label = if (runtimeStatus.numpyAvailable) "PY+NP" else "PY",
                  color = if (runtimeStatus.pythonReady) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.tertiary,
                  onClick = { navigateTo("python") },
                )
                StatusPill(
                  label = if (mcpState.running) "MCP :${mcpState.port}" else "MCP OFF",
                  color = if (mcpState.running) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.error,
                  onClick = { navigateTo("mcp") },
                )
              }
            }
            activeOperation?.let {
              LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            }
            SyncBanner(badge = syncBadge, onDismiss = { viewModel.dismissSyncBadge() })
          }
          HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)

          Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
            NavHost(navController = navController, startDestination = "home") {
              composable("home") {
                HomeScreen(
                  viewModel = viewModel,
                  onNavigate = ::navigateTo,
                  onPickModelFile = { modelPicker.launch(arrayOf("*/*")) },
                )
              }
              composable("workspace") { WorkspaceScreen(viewModel) }
              composable("models") {
                ModelsScreen(
                  viewModel = viewModel,
                  onPickModelFile = { modelPicker.launch(arrayOf("*/*")) },
                  onOpenInInference = { navigateTo("inference") },
                )
              }
              composable("python") { PythonIdeScreen(viewModel) }
              composable("more") {
                MoreScreen(viewModel = viewModel, onNavigate = ::navigateTo)
              }
              composable("training") {
                BackHandler(enabled = !useRail) { navigateTo("home") }
                TrainingScreen(
                  viewModel = viewModel,
                  onOpenInInference = { navigateTo("inference") },
                  onOpenDatasets = { navigateTo("datasets") },
                )
              }
              composable("inference") {
                BackHandler(enabled = !useRail) { navigateTo("more") }
                InferenceScreen(viewModel)
              }
              composable("datasets") {
                BackHandler(enabled = !useRail) { navigateTo("more") }
                DatasetsScreen(
                  viewModel = viewModel,
                  onPickDatasetFile = { datasetPicker.launch(arrayOf("*/*")) },
                  onOpenInPython = { navigateTo("python") },
                )
              }
              composable("experiments") {
                BackHandler(enabled = !useRail) { navigateTo("more") }
                ExperimentsScreen(viewModel)
              }
              composable("hardware") {
                BackHandler(enabled = !useRail) { navigateTo("more") }
                HardwareScreen(viewModel)
              }
              composable("mcp") {
                BackHandler(enabled = !useRail) { navigateTo("more") }
                McpScreen(viewModel)
              }
              composable("settings") {
                BackHandler(enabled = !useRail) { navigateTo("more") }
                SettingsScreen(viewModel)
              }
            }
          }
        }
      }
    }

    VulkanSlidingPanel(
      visible = showVulkanPanel,
      vulkanEnabled = vulkanEnabled,
      runtimeStatus = runtimeStatus,
      hardwareProfile = hardwareProfile,
      onToggleVulkan = { viewModel.setVulkanEnabled(it) },
      onReprobe = { viewModel.reprobeComputeRuntime() },
      onDismiss = { showVulkanPanel = false },
    )
  }
}
