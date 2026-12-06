package com.example

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollToNode
import androidx.test.core.app.ApplicationProvider
import com.example.execlab.app.ExecuLabApplication
import com.example.execlab.app.navigation.ExecuLabApp
import com.example.execlab.feature.workspace.ExecuLabViewModel
import com.example.ui.theme.ExecuLabTheme
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class ExampleRobolectricTest {

  @get:Rule
  val composeTestRule = createComposeRule()

  @Test
  fun `read string from context matches ExecuLab X`() {
    val app = ApplicationProvider.getApplicationContext<ExecuLabApplication>()
    val appName = app.getString(R.string.app_name)
    assertEquals("ExecuLab X", appName)
  }

  @Test
  fun `execuLab app renders home dashboard and navigates across 5 primary hubs`() {
    val app = ApplicationProvider.getApplicationContext<ExecuLabApplication>()
    val viewModel = ExecuLabViewModel(app)

    composeTestRule.setContent {
      ExecuLabTheme {
        ExecuLabApp(viewModel = viewModel)
      }
    }
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("home_screen").assertIsDisplayed()
    composeTestRule.onNodeWithTag("home_screen").performScrollToNode(hasTestTag("home_quick_create_project"))
    composeTestRule.onNodeWithTag("home_quick_create_project").assertIsDisplayed()
    composeTestRule.onNodeWithTag("home_screen").performScrollToNode(hasTestTag("run_numpy_diag_btn"))
    composeTestRule.onNodeWithTag("run_numpy_diag_btn").assertIsDisplayed()

    // Navigate to Workspace
    composeTestRule.onNodeWithTag("nav_workspace").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("workspace_screen").assertIsDisplayed()

    // Navigate to Models
    composeTestRule.onNodeWithTag("nav_models").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("models_screen").assertIsDisplayed()

    // Navigate to Python
    composeTestRule.onNodeWithTag("nav_python").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("python_ide_screen").assertIsDisplayed()

    // Navigate to More hub
    composeTestRule.onNodeWithTag("nav_more").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("more_screen").assertIsDisplayed()

    // Navigate into Inference Workbench inside More hub
    composeTestRule.onNodeWithTag("more_screen").performScrollToNode(hasTestTag("more_inference"))
    composeTestRule.onNodeWithTag("more_inference").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("inference_screen").assertIsDisplayed()

    // Navigate back to More -> Datasets -> Experiments -> Hardware -> MCP -> Settings
    composeTestRule.onNodeWithTag("nav_more").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("more_screen").performScrollToNode(hasTestTag("more_datasets"))
    composeTestRule.onNodeWithTag("more_datasets").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("datasets_screen").assertIsDisplayed()

    composeTestRule.onNodeWithTag("nav_more").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("more_screen").performScrollToNode(hasTestTag("more_experiments"))
    composeTestRule.onNodeWithTag("more_experiments").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("experiments_screen").assertIsDisplayed()

    composeTestRule.onNodeWithTag("nav_more").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("more_screen").performScrollToNode(hasTestTag("more_hardware"))
    composeTestRule.onNodeWithTag("more_hardware").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("hardware_screen").assertIsDisplayed()

    composeTestRule.onNodeWithTag("nav_more").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("more_screen").performScrollToNode(hasTestTag("more_mcp"))
    composeTestRule.onNodeWithTag("more_mcp").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("mcp_screen").assertIsDisplayed()

    composeTestRule.onNodeWithTag("nav_more").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("more_screen").performScrollToNode(hasTestTag("more_settings"))
    composeTestRule.onNodeWithTag("more_settings").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("settings_screen").assertIsDisplayed()

    // Navigate to Home -> Create & Train Model Quick Action -> TrainingScreen + 4 Tabs
    composeTestRule.onNodeWithTag("nav_home").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("home_screen").performScrollToNode(hasTestTag("home_quick_create_train_model"))
    composeTestRule.onNodeWithTag("home_quick_create_train_model").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("training_screen").assertIsDisplayed()

    composeTestRule.onNodeWithTag("training_tab_create").assertIsDisplayed()
    composeTestRule.onNodeWithTag("training_tab_configure").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("training_tab_monitor").performClick()
    composeTestRule.waitForIdle()
    composeTestRule.onNodeWithTag("training_tab_export").performClick()
    composeTestRule.waitForIdle()
  }
}
