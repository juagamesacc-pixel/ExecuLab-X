package com.example.execlab.feature.workspace

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.Archive
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.CreateNewFolder
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.Download
import androidx.compose.material.icons.outlined.DriveFileRenameOutline
import androidx.compose.material.icons.outlined.Edit
import androidx.compose.material.icons.outlined.Folder
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Save
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.UploadFile
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.execlab.core.common.BackendType
import com.example.execlab.core.database.FileEntryEntity
import com.example.execlab.core.database.ProjectEntity
import com.example.ui.theme.MonoFontFamily

@Composable
fun WorkspaceScreen(viewModel: ExecuLabViewModel) {
  val projects by viewModel.projects.collectAsStateWithLifecycle()
  val activeProjectId by viewModel.activeProjectId.collectAsStateWithLifecycle()
  val files by viewModel.activeFiles.collectAsStateWithLifecycle()
  val recentFiles by viewModel.recentFiles.collectAsStateWithLifecycle()
  val selectedPath by viewModel.selectedFilePath.collectAsStateWithLifecycle()
  val editorText by viewModel.editorText.collectAsStateWithLifecycle()
  val editorDirty by viewModel.editorDirty.collectAsStateWithLifecycle()
  val searchMatches by viewModel.searchMatches.collectAsStateWithLifecycle()
  val consoleText by viewModel.lastPythonConsole.collectAsStateWithLifecycle()

  val activeProject = projects.firstOrNull { it.id == activeProjectId }

  var showNewProjectDialog by remember { mutableStateOf(false) }
  var showEditProjectDialog by remember { mutableStateOf(false) }
  var showNewFileDialog by remember { mutableStateOf(false) }
  var showNewDirDialog by remember { mutableStateOf(false) }
  var renameTargetPath by remember { mutableStateOf<String?>(null) }
  var pendingExportPath by remember { mutableStateOf<String?>(null) }
  var searchQuery by remember { mutableStateOf("") }
  var activePhonePanel by remember { mutableStateOf("files") } // files | editor | output

  val importWorkspaceFilePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
    if (uri != null) viewModel.importFileIntoWorkspace(uri, "data")
  }
  val importBundlePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
    if (uri != null) viewModel.importProjectBundleFromUri(uri, "Imported Project")
  }
  val exportFileLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("*/*")) { uri: Uri? ->
    val path = pendingExportPath
    pendingExportPath = null
    if (uri != null && path != null) {
      viewModel.exportWorkspaceFileToUri(uri, path)
    }
  }
  val exportBundleLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { uri: Uri? ->
    if (uri != null) viewModel.exportProjectBundleToUri(uri)
  }

  Column(
    modifier = Modifier
      .fillMaxSize()
      .padding(10.dp)
      .testTag("workspace_screen"),
    verticalArrangement = Arrangement.spacedBy(8.dp),
  ) {
    // Project Switcher & Lifecycle Actions
    Row(
      modifier = Modifier
        .fillMaxWidth()
        .horizontalScroll(rememberScrollState()),
      horizontalArrangement = Arrangement.spacedBy(6.dp),
      verticalAlignment = Alignment.CenterVertically,
    ) {
      projects.forEach { p ->
        FilterChip(
          selected = p.id == activeProjectId,
          onClick = { viewModel.selectProject(p.id) },
          label = { Text(p.name, maxLines = 1) },
        )
      }
      OutlinedButton(
        onClick = { showNewProjectDialog = true },
        modifier = Modifier.testTag("new_project_btn"),
      ) {
        Icon(Icons.Outlined.Add, contentDescription = "New project", modifier = Modifier.size(16.dp))
        Text(" Project", style = MaterialTheme.typography.labelMedium)
      }
      if (activeProject != null) {
        OutlinedButton(
          onClick = { showEditProjectDialog = true },
          modifier = Modifier.testTag("edit_project_btn"),
        ) {
          Icon(Icons.Outlined.Settings, contentDescription = "Configure project", modifier = Modifier.size(16.dp))
          Text(" Config", style = MaterialTheme.typography.labelMedium)
        }
        OutlinedButton(
          onClick = { viewModel.duplicateProject(activeProject.id) },
          modifier = Modifier.testTag("duplicate_project_btn"),
        ) {
          Icon(Icons.Outlined.ContentCopy, contentDescription = "Duplicate project", modifier = Modifier.size(16.dp))
          Text(" Clone", style = MaterialTheme.typography.labelMedium)
        }
        OutlinedButton(
          onClick = {
            val safe = activeProject.name.lowercase().replace(Regex("[^a-z0-9]+"), "_").ifBlank { "project" }
            exportBundleLauncher.launch("${safe}_bundle.zip")
          },
          modifier = Modifier.testTag("export_bundle_btn"),
        ) {
          Icon(Icons.Outlined.Archive, contentDescription = "Export project ZIP", modifier = Modifier.size(16.dp))
          Text(" Export ZIP", style = MaterialTheme.typography.labelMedium)
        }
      }
      OutlinedButton(
        onClick = { importBundlePicker.launch(arrayOf("application/zip", "*/*")) },
        modifier = Modifier.testTag("import_bundle_btn"),
      ) {
        Icon(Icons.Outlined.UploadFile, contentDescription = "Import project ZIP", modifier = Modifier.size(16.dp))
        Text(" Import ZIP", style = MaterialTheme.typography.labelMedium)
      }
    }

    // Recent Files Quick Strip
    if (recentFiles.isNotEmpty()) {
      Row(
        modifier = Modifier
          .fillMaxWidth()
          .horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalAlignment = Alignment.CenterVertically,
      ) {
        Text("Recent:", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        recentFiles.forEach { rel ->
          FilterChip(
            selected = rel == selectedPath,
            onClick = {
              viewModel.openFile(rel)
              activePhonePanel = "editor"
            },
            label = { Text(rel.substringAfterLast('/'), style = MaterialTheme.typography.labelSmall) },
          )
        }
      }
    }

    // Search & File Toolbar
    Row(
      modifier = Modifier.fillMaxWidth(),
      horizontalArrangement = Arrangement.spacedBy(4.dp),
      verticalAlignment = Alignment.CenterVertically,
    ) {
      OutlinedTextField(
        value = searchQuery,
        onValueChange = {
          searchQuery = it
          viewModel.searchWorkspace(it)
        },
        placeholder = { Text("Search files & symbols...", style = MaterialTheme.typography.bodySmall) },
        leadingIcon = { Icon(Icons.Outlined.Search, contentDescription = "Search") },
        singleLine = true,
        modifier = Modifier.weight(1f),
      )
      IconButton(
        onClick = { showNewFileDialog = true },
        modifier = Modifier.minimumInteractiveComponentSize().testTag("create_file_btn"),
      ) {
        Icon(Icons.Outlined.Add, contentDescription = "Create file")
      }
      IconButton(
        onClick = { showNewDirDialog = true },
        modifier = Modifier.minimumInteractiveComponentSize().testTag("create_dir_btn"),
      ) {
        Icon(Icons.Outlined.CreateNewFolder, contentDescription = "Create folder")
      }
      IconButton(
        onClick = { importWorkspaceFilePicker.launch(arrayOf("*/*")) },
        modifier = Modifier.minimumInteractiveComponentSize().testTag("import_workspace_file_btn"),
      ) {
        Icon(Icons.Outlined.UploadFile, contentDescription = "Import external file")
      }
    }

    if (searchQuery.isNotBlank() && searchMatches.isNotEmpty()) {
      StudioCard {
        Text("Search Matches (${searchMatches.size})", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary)
        searchMatches.take(5).forEach { m ->
          Row(
            modifier = Modifier
              .fillMaxWidth()
              .clickable {
                viewModel.openFile(m.relativePath)
                activePhonePanel = "editor"
              }
              .padding(vertical = 3.dp),
          ) {
            Text("${m.relativePath}:${m.lineNumber}  ${m.linePreview}", style = MaterialTheme.typography.labelSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
          }
        }
      }
    }

    BoxWithConstraints(modifier = Modifier.weight(1f).fillMaxWidth()) {
      val isWide = maxWidth >= 600.dp
      if (isWide) {
        Row(
          modifier = Modifier.fillMaxSize(),
          horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
          FileExplorerPane(
            files = files,
            selectedPath = selectedPath,
            onSelectFile = { viewModel.openFile(it) },
            onRenameOrMovePath = { renameTargetPath = it },
            onExportPath = { rel ->
              pendingExportPath = rel
              exportFileLauncher.launch(rel.substringAfterLast('/'))
            },
            onDeletePath = { viewModel.deleteWorkspacePath(it) },
            modifier = Modifier.weight(0.40f).fillMaxHeight(),
          )
          EditorAndOutputPane(
            selectedPath = selectedPath,
            editorText = editorText,
            editorDirty = editorDirty,
            consoleText = consoleText,
            onTextChange = { viewModel.updateEditorText(it) },
            onSave = { viewModel.saveActiveFile() },
            onRun = { viewModel.runActiveEditorScript() },
            modifier = Modifier.weight(0.60f).fillMaxHeight(),
          )
        }
      } else {
        Column(modifier = Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
          Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            listOf("files" to "Explorer (${files.size})", "editor" to "Editor", "output" to "Output").forEach { (key, label) ->
              FilterChip(
                selected = activePhonePanel == key,
                onClick = { activePhonePanel = key },
                label = { Text(label, style = MaterialTheme.typography.labelMedium) },
              )
            }
          }
          when (activePhonePanel) {
            "files" -> FileExplorerPane(
              files = files,
              selectedPath = selectedPath,
              onSelectFile = {
                viewModel.openFile(it)
                activePhonePanel = "editor"
              },
              onRenameOrMovePath = { renameTargetPath = it },
              onExportPath = { rel ->
                pendingExportPath = rel
                exportFileLauncher.launch(rel.substringAfterLast('/'))
              },
              onDeletePath = { viewModel.deleteWorkspacePath(it) },
              modifier = Modifier.fillMaxSize(),
            )
            "editor" -> EditorAndOutputPane(
              selectedPath = selectedPath,
              editorText = editorText,
              editorDirty = editorDirty,
              consoleText = consoleText,
              onTextChange = { viewModel.updateEditorText(it) },
              onSave = { viewModel.saveActiveFile() },
              onRun = {
                viewModel.runActiveEditorScript()
                activePhonePanel = "output"
              },
              modifier = Modifier.fillMaxSize(),
            )
            else -> StudioCard(modifier = Modifier.fillMaxSize()) {
              Text("Execution Output", style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.primary)
              Text(
                consoleText.ifBlank { "No execution output yet." },
                style = TextStyle(fontFamily = MonoFontFamily, fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurface),
                modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
              )
            }
          }
        }
      }
    }
  }

  if (showNewProjectDialog) {
    SimpleCreateDialog(
      title = "Create Project",
      label = "Project Name",
      initial = "New Experiment Lab",
      onDismiss = { showNewProjectDialog = false },
      onConfirm = { name ->
        viewModel.createProject(name, "Created in ExecuLab X")
        showNewProjectDialog = false
      },
    )
  }

  if (showEditProjectDialog && activeProject != null) {
    ProjectConfigDialog(
      project = activeProject,
      canDelete = projects.size > 1,
      onDismiss = { showEditProjectDialog = false },
      onSave = { name, desc, backend ->
        viewModel.updateProjectConfig(activeProject.id, name, desc, backend)
        showEditProjectDialog = false
      },
      onDelete = {
        viewModel.deleteProject(activeProject.id)
        showEditProjectDialog = false
      },
    )
  }

  if (showNewFileDialog) {
    SimpleCreateDialog(
      title = "Create Workspace File",
      label = "Relative path (e.g. scripts/test.py)",
      initial = "scripts/experiment.py",
      onDismiss = { showNewFileDialog = false },
      onConfirm = { path ->
        viewModel.createWorkspaceFile(path, "# ExecuLab X script\nimport numpy as np\nprint('Ready')\n")
        showNewFileDialog = false
      },
    )
  }

  if (showNewDirDialog) {
    SimpleCreateDialog(
      title = "Create Directory",
      label = "Relative directory path",
      initial = "experiments/run_01",
      onDismiss = { showNewDirDialog = false },
      onConfirm = { path ->
        viewModel.createWorkspaceDir(path)
        showNewDirDialog = false
      },
    )
  }

  renameTargetPath?.let { fromPath ->
    SimpleCreateDialog(
      title = "Rename / Move Path",
      label = "New relative path",
      initial = fromPath,
      onDismiss = { renameTargetPath = null },
      onConfirm = { newPath ->
        val isRename = fromPath.substringBeforeLast('/', "") == newPath.substringBeforeLast('/', "")
        viewModel.renameWorkspacePath(fromPath, newPath, isRename = isRename)
        renameTargetPath = null
      },
    )
  }
}

@Composable
private fun FileExplorerPane(
  files: List<FileEntryEntity>,
  selectedPath: String?,
  onSelectFile: (String) -> Unit,
  onRenameOrMovePath: (String) -> Unit,
  onExportPath: (String) -> Unit,
  onDeletePath: (String) -> Unit,
  modifier: Modifier = Modifier,
) {
  StudioCard(modifier = modifier) {
    Text("Files (${files.size})", style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.onSurface)
    if (files.isEmpty()) {
      EmptyStudioState(
        icon = Icons.Outlined.Folder,
        title = "Empty Project Workspace",
        hint = "Create a Python script, folder, or import files from your device.",
      )
    } else {
      LazyColumn(
        modifier = Modifier.fillMaxSize(),
        verticalArrangement = Arrangement.spacedBy(4.dp),
        contentPadding = PaddingValues(vertical = 4.dp),
      ) {
        items(files, key = { it.id }) { entry ->
          val isSelected = entry.relativePath == selectedPath
          Row(
            modifier = Modifier
              .fillMaxWidth()
              .background(
                if (isSelected) MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.45f)
                else MaterialTheme.colorScheme.surface,
                MaterialTheme.shapes.small,
              )
              .border(1.dp, MaterialTheme.colorScheme.outlineVariant, MaterialTheme.shapes.small)
              .clickable { if (!entry.isDirectory) onSelectFile(entry.relativePath) }
              .padding(horizontal = 8.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Icon(
              imageVector = if (entry.isDirectory) Icons.Outlined.Folder else Icons.Outlined.Description,
              contentDescription = entry.relativePath,
              tint = if (entry.isDirectory) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.primary,
              modifier = Modifier.size(16.dp),
            )
            Spacer(Modifier.width(8.dp))
            Column(modifier = Modifier.weight(1f)) {
              Text(entry.relativePath, style = MaterialTheme.typography.labelMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
              Text(
                "${if (entry.isDirectory) "dir" else formatBytes(entry.sizeBytes)} • rev ${entry.revision} • ${entry.lastModifiedBy}",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
            }
            IconButton(
              onClick = { onRenameOrMovePath(entry.relativePath) },
              modifier = Modifier.minimumInteractiveComponentSize().size(32.dp),
            ) {
              Icon(Icons.Outlined.DriveFileRenameOutline, contentDescription = "Rename or move ${entry.relativePath}", tint = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.size(16.dp))
            }
            if (!entry.isDirectory) {
              IconButton(
                onClick = { onExportPath(entry.relativePath) },
                modifier = Modifier.minimumInteractiveComponentSize().size(32.dp),
              ) {
                Icon(Icons.Outlined.Download, contentDescription = "Export ${entry.relativePath}", tint = MaterialTheme.colorScheme.primary, modifier = Modifier.size(16.dp))
              }
            }
            IconButton(
              onClick = { onDeletePath(entry.relativePath) },
              modifier = Modifier.minimumInteractiveComponentSize().size(32.dp),
            ) {
              Icon(Icons.Outlined.Delete, contentDescription = "Delete ${entry.relativePath}", tint = MaterialTheme.colorScheme.error, modifier = Modifier.size(16.dp))
            }
          }
        }
      }
    }
  }
}

@Composable
private fun EditorAndOutputPane(
  selectedPath: String?,
  editorText: String,
  editorDirty: Boolean,
  consoleText: String,
  onTextChange: (String) -> Unit,
  onSave: () -> Unit,
  onRun: () -> Unit,
  modifier: Modifier = Modifier,
) {
  StudioCard(modifier = modifier) {
    Row(
      modifier = Modifier.fillMaxWidth(),
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      Text(
        text = (selectedPath ?: "Select a file") + if (editorDirty) " *" else "",
        style = MaterialTheme.typography.labelMedium,
        color = MaterialTheme.colorScheme.primary,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
        modifier = Modifier.weight(1f),
      )
      Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        OutlinedButton(onClick = onSave, enabled = selectedPath != null) {
          Icon(Icons.Outlined.Save, contentDescription = "Save file", modifier = Modifier.size(15.dp))
          Text(" Save", style = MaterialTheme.typography.labelMedium)
        }
        Button(onClick = onRun, enabled = selectedPath != null) {
          Icon(Icons.Outlined.PlayArrow, contentDescription = "Run script", modifier = Modifier.size(15.dp))
          Text(" Run", style = MaterialTheme.typography.labelMedium)
        }
      }
    }
    BasicTextField(
      value = editorText,
      onValueChange = onTextChange,
      textStyle = TextStyle(
        fontFamily = MonoFontFamily,
        fontSize = 12.sp,
        lineHeight = 18.sp,
        color = MaterialTheme.colorScheme.onSurface,
      ),
      cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
      visualTransformation = PythonSyntaxTransformation(
        keywordColor = MaterialTheme.colorScheme.primary,
        stringColor = MaterialTheme.colorScheme.secondary,
        commentColor = MaterialTheme.colorScheme.onSurfaceVariant,
        numberColor = MaterialTheme.colorScheme.tertiary,
        builtinColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.8f),
      ),
      modifier = Modifier
        .weight(0.65f)
        .fillMaxWidth()
        .background(MaterialTheme.colorScheme.surface, MaterialTheme.shapes.small)
        .border(1.dp, MaterialTheme.colorScheme.outlineVariant, MaterialTheme.shapes.small)
        .padding(8.dp)
        .verticalScroll(rememberScrollState()),
    )
    if (consoleText.isNotBlank()) {
      Text(
        text = consoleText,
        style = TextStyle(fontFamily = MonoFontFamily, fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurfaceVariant),
        maxLines = 6,
        overflow = TextOverflow.Ellipsis,
        modifier = Modifier
          .weight(0.35f)
          .fillMaxWidth()
          .background(MaterialTheme.colorScheme.surfaceContainerLowest, MaterialTheme.shapes.small)
          .padding(6.dp)
          .verticalScroll(rememberScrollState()),
      )
    }
  }
}

@Composable
private fun ProjectConfigDialog(
  project: ProjectEntity,
  canDelete: Boolean,
  onDismiss: () -> Unit,
  onSave: (String, String, BackendType) -> Unit,
  onDelete: () -> Unit,
) {
  var name by remember { mutableStateOf(project.name) }
  var description by remember { mutableStateOf(project.description) }
  var backend by remember {
    mutableStateOf(BackendType.entries.firstOrNull { it.wireName == project.activeBackend } ?: BackendType.AUTO)
  }

  AlertDialog(
    onDismissRequest = onDismiss,
    title = {
      Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Icon(Icons.Outlined.Edit, contentDescription = "Project settings")
        Text("Project Configuration", style = MaterialTheme.typography.titleMedium)
      }
    },
    text = {
      Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedTextField(
          value = name,
          onValueChange = { name = it },
          label = { Text("Project Name") },
          singleLine = true,
          modifier = Modifier.fillMaxWidth(),
        )
        OutlinedTextField(
          value = description,
          onValueChange = { description = it },
          label = { Text("Description") },
          modifier = Modifier.fillMaxWidth(),
        )
        Text("Preferred Acceleration Backend", style = MaterialTheme.typography.labelMedium)
        Row(
          modifier = Modifier.horizontalScroll(rememberScrollState()),
          horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
          listOf(BackendType.AUTO, BackendType.XNNPACK, BackendType.VULKAN, BackendType.CPU_REFERENCE).forEach { b ->
            FilterChip(
              selected = backend == b,
              onClick = { backend = b },
              label = { Text(b.displayName, style = MaterialTheme.typography.labelSmall) },
            )
          }
        }
        if (canDelete) {
          OutlinedButton(onClick = onDelete, modifier = Modifier.fillMaxWidth()) {
            Icon(Icons.Outlined.Delete, contentDescription = "Delete project", tint = MaterialTheme.colorScheme.error, modifier = Modifier.size(16.dp))
            Text(" Delete Project", color = MaterialTheme.colorScheme.error)
          }
        }
      }
    },
    confirmButton = {
      Button(onClick = { if (name.isNotBlank()) onSave(name.trim(), description.trim(), backend) }) {
        Text("Save")
      }
    },
    dismissButton = {
      TextButton(onClick = onDismiss) { Text("Cancel") }
    },
  )
}

@Composable
fun SimpleCreateDialog(
  title: String,
  label: String,
  initial: String,
  onDismiss: () -> Unit,
  onConfirm: (String) -> Unit,
) {
  var value by remember { mutableStateOf(initial) }
  AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text(title, style = MaterialTheme.typography.titleMedium) },
    text = {
      OutlinedTextField(
        value = value,
        onValueChange = { value = it },
        label = { Text(label) },
        singleLine = true,
        modifier = Modifier.fillMaxWidth(),
      )
    },
    confirmButton = {
      Button(onClick = { if (value.isNotBlank()) onConfirm(value.trim()) }) {
        Text("Confirm")
      }
    },
    dismissButton = {
      TextButton(onClick = onDismiss) { Text("Cancel") }
    },
  )
}
