package com.example.execlab.core.filesystem

import android.content.Context
import com.example.execlab.core.common.EventSource
import com.example.execlab.core.common.EventType
import com.example.execlab.core.common.IdGenerator
import com.example.execlab.core.common.PathSecurityException
import com.example.execlab.core.common.RevisionConflictException
import com.example.execlab.core.database.FileEntryDao
import com.example.execlab.core.database.FileEntryEntity
import com.example.execlab.core.events.ApplicationEventBus
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream

data class SearchMatch(
  val relativePath: String,
  val lineNumber: Int,
  val linePreview: String,
)

data class StorageBreakdown(
  val projectsBytes: Long,
  val modelsBytes: Long,
  val datasetsBytes: Long,
  val tensorsBytes: Long,
  val experimentsBytes: Long,
  val logsBytes: Long,
  val cacheBytes: Long,
) {
  val totalBytes: Long
    get() = projectsBytes + modelsBytes + datasetsBytes + tensorsBytes + experimentsBytes + logsBytes + cacheBytes
}

class FilesystemService(
  private val context: Context,
  private val fileEntryDao: FileEntryDao,
  private val eventBus: ApplicationEventBus,
) {
  private val fsMutex = Mutex()

  val labRoot: File by lazy { File(context.filesDir, "execlab").apply { mkdirs() } }
  val projectsRoot: File by lazy { File(labRoot, "projects").apply { mkdirs() } }
  val modelsRoot: File by lazy { File(labRoot, "models").apply { mkdirs() } }
  val datasetsRoot: File by lazy { File(labRoot, "datasets").apply { mkdirs() } }
  val tensorsRoot: File by lazy { File(labRoot, "tensors").apply { mkdirs() } }
  val experimentsRoot: File by lazy { File(labRoot, "experiments").apply { mkdirs() } }
  val logsRoot: File by lazy { File(labRoot, "logs").apply { mkdirs() } }
  val tempRoot: File by lazy { File(context.cacheDir, "execlab_tmp").apply { mkdirs() } }

  fun projectDir(projectId: String): File {
    val sanitized = projectId.replace(Regex("[^a-zA-Z0-9_\\-]"), "")
    require(sanitized.isNotEmpty() && sanitized == projectId) {
      "Invalid projectId: $projectId"
    }
    return File(projectsRoot, sanitized).apply { mkdirs() }
  }

  /**
   * Canonical path validation preventing path traversal ("../", symlinks escaping project root).
   */
  fun resolveSafePath(projectId: String, relativePath: String): File {
    val root = projectDir(projectId)
    val rootCanonical = root.canonicalFile
    val cleaned = relativePath.trim().trimStart('/')
    if (cleaned.isEmpty() || cleaned == ".") return rootCanonical
    if (cleaned.contains('\u0000')) {
      throw PathSecurityException("Null byte in path: $relativePath")
    }
    val candidate = File(rootCanonical, cleaned).canonicalFile
    val rootPrefix = rootCanonical.path.let { if (it.endsWith(File.separator)) it else it + File.separator }
    if (candidate.path != rootCanonical.path && !candidate.path.startsWith(rootPrefix)) {
      throw PathSecurityException("Path traversal blocked: $relativePath resolves outside project root")
    }
    return candidate
  }

  fun relativePathOf(projectId: String, file: File): String {
    val rootCanonical = projectDir(projectId).canonicalFile
    val targetCanonical = file.canonicalFile
    if (targetCanonical.path == rootCanonical.path) return ""
    val prefix = rootCanonical.path.let { if (it.endsWith(File.separator)) it else it + File.separator }
    if (!targetCanonical.path.startsWith(prefix)) {
      throw PathSecurityException("File outside project root: ${targetCanonical.path}")
    }
    return targetCanonical.path.removePrefix(prefix).replace(File.separatorChar, '/')
  }

  suspend fun listDirectory(projectId: String, relativeDir: String = ""): List<FileEntryEntity> =
    withContext(Dispatchers.IO) {
      val dir = resolveSafePath(projectId, relativeDir)
      if (!dir.exists() || !dir.isDirectory) return@withContext emptyList()
      syncProjectIndex(projectId, EventSource.SYSTEM, emitEvents = false)
      val prefix = relativePathOf(projectId, dir)
      val all = fileEntryDao.getByProject(projectId)
      if (prefix.isEmpty()) {
        all.filter { !it.relativePath.contains('/') }
      } else {
        all.filter { entry ->
          entry.relativePath.startsWith("$prefix/") &&
            !entry.relativePath.removePrefix("$prefix/").contains('/')
        }
      }
    }

  suspend fun createFile(
    projectId: String,
    relativePath: String,
    content: String,
    source: EventSource,
  ): FileEntryEntity = writeFileInternal(
    projectId = projectId,
    relativePath = relativePath,
    bytes = content.toByteArray(Charsets.UTF_8),
    source = source,
    overwrite = false,
    expectedRevision = null,
  )

  suspend fun writeFile(
    projectId: String,
    relativePath: String,
    content: String,
    source: EventSource,
    expectedRevision: Long? = null,
  ): FileEntryEntity = writeFileInternal(
    projectId = projectId,
    relativePath = relativePath,
    bytes = content.toByteArray(Charsets.UTF_8),
    source = source,
    overwrite = true,
    expectedRevision = expectedRevision,
  )

  suspend fun writeBytes(
    projectId: String,
    relativePath: String,
    bytes: ByteArray,
    source: EventSource,
    expectedRevision: Long? = null,
  ): FileEntryEntity = writeFileInternal(
    projectId = projectId,
    relativePath = relativePath,
    bytes = bytes,
    source = source,
    overwrite = true,
    expectedRevision = expectedRevision,
  )

  private suspend fun writeFileInternal(
    projectId: String,
    relativePath: String,
    bytes: ByteArray,
    source: EventSource,
    overwrite: Boolean,
    expectedRevision: Long?,
  ): FileEntryEntity = withContext(Dispatchers.IO) {
    fsMutex.withLock {
      val target = resolveSafePath(projectId, relativePath)
      val normRel = relativePathOf(projectId, target)
      require(normRel.isNotEmpty()) { "Cannot overwrite project root as file" }
      val existing = fileEntryDao.getByPath(projectId, normRel)
      if (!overwrite && target.exists()) {
        throw IllegalStateException("File already exists: $normRel")
      }
      if (expectedRevision != null && existing != null && existing.revision != expectedRevision) {
        throw RevisionConflictException(normRel, expectedRevision, existing.revision)
      }

      target.parentFile?.mkdirs()
      // Ensure parent directories are indexed
      indexParentDirectories(projectId, normRel, source)

      // Atomic write via temp file in cache + rename/copy
      val temp = File.createTempFile("atomic_", ".tmp", target.parentFile)
      try {
        temp.writeBytes(bytes)
        if (!temp.renameTo(target)) {
          temp.copyTo(target, overwrite = true)
          temp.delete()
        }
      } catch (t: Throwable) {
        temp.delete()
        throw t
      }

      val isNew = existing == null
      val nextRev = (existing?.revision ?: 0L) + 1L
      val entity = FileEntryEntity(
        id = existing?.id ?: IdGenerator.newId("file"),
        projectId = projectId,
        relativePath = normRel,
        name = target.name,
        isDirectory = false,
        sizeBytes = target.length(),
        sha256 = sha256Hex(bytes),
        mimeType = guessMimeType(target.name),
        updatedAtMs = System.currentTimeMillis(),
        lastModifiedBy = source.wireName,
        revision = nextRev,
      )
      fileEntryDao.upsert(entity)
      eventBus.emit(
        type = if (isNew) EventType.FILE_CREATED else EventType.FILE_UPDATED,
        source = source,
        summary = "${if (isNew) "Created" else "Updated"} $normRel",
        projectId = projectId,
        resourceId = entity.id,
        revision = entity.revision,
        payload = mapOf("path" to normRel, "size" to entity.sizeBytes.toString()),
      )
      entity
    }
  }

  suspend fun readFile(
    projectId: String,
    relativePath: String,
    startLine: Int? = null,
    endLine: Int? = null,
  ): String = withContext(Dispatchers.IO) {
    val file = resolveSafePath(projectId, relativePath)
    require(file.exists() && file.isFile) { "File not found: $relativePath" }
    val text = file.readText(Charsets.UTF_8)
    if (startLine == null && endLine == null) return@withContext text
    val lines = text.lines()
    val from = ((startLine ?: 1) - 1).coerceIn(0, lines.size)
    val to = (endLine ?: lines.size).coerceIn(from, lines.size)
    lines.subList(from, to).joinToString("\n")
  }

  suspend fun readBytes(projectId: String, relativePath: String): ByteArray = withContext(Dispatchers.IO) {
    val file = resolveSafePath(projectId, relativePath)
    require(file.exists() && file.isFile) { "File not found: $relativePath" }
    file.readBytes()
  }

  suspend fun createDirectory(
    projectId: String,
    relativePath: String,
    source: EventSource,
  ): FileEntryEntity = withContext(Dispatchers.IO) {
    fsMutex.withLock {
      val dir = resolveSafePath(projectId, relativePath)
      val normRel = relativePathOf(projectId, dir)
      require(normRel.isNotEmpty()) { "Directory path cannot be empty" }
      if (!dir.exists()) {
        check(dir.mkdirs()) { "Failed to create directory: $normRel" }
      }
      indexParentDirectories(projectId, normRel, source)
      val existing = fileEntryDao.getByPath(projectId, normRel)
      val entity = FileEntryEntity(
        id = existing?.id ?: IdGenerator.newId("dir"),
        projectId = projectId,
        relativePath = normRel,
        name = dir.name,
        isDirectory = true,
        sizeBytes = 0L,
        sha256 = "",
        mimeType = "inode/directory",
        updatedAtMs = System.currentTimeMillis(),
        lastModifiedBy = source.wireName,
        revision = (existing?.revision ?: 0L) + 1L,
      )
      fileEntryDao.upsert(entity)
      eventBus.emit(
        type = EventType.DIRECTORY_CREATED,
        source = source,
        summary = "Created directory $normRel",
        projectId = projectId,
        resourceId = entity.id,
        revision = entity.revision,
        payload = mapOf("path" to normRel),
      )
      entity
    }
  }

  suspend fun renamePath(
    projectId: String,
    fromRelativePath: String,
    toRelativePath: String,
    source: EventSource,
  ): FileEntryEntity = movePath(projectId, fromRelativePath, toRelativePath, source, isRename = true)

  suspend fun movePath(
    projectId: String,
    fromRelativePath: String,
    toRelativePath: String,
    source: EventSource,
    isRename: Boolean = false,
  ): FileEntryEntity = withContext(Dispatchers.IO) {
    fsMutex.withLock {
      val fromFile = resolveSafePath(projectId, fromRelativePath)
      val toFile = resolveSafePath(projectId, toRelativePath)
      val fromRel = relativePathOf(projectId, fromFile)
      val toRel = relativePathOf(projectId, toFile)
      require(fromFile.exists()) { "Source path does not exist: $fromRel" }
      require(!toFile.exists()) { "Destination path already exists: $toRel" }
      toFile.parentFile?.mkdirs()
      val moved = fromFile.renameTo(toFile)
      if (!moved) {
        if (fromFile.isDirectory) {
          fromFile.copyRecursively(toFile, overwrite = false)
          fromFile.deleteRecursively()
        } else {
          fromFile.copyTo(toFile, overwrite = false)
          fromFile.delete()
        }
      }
      fileEntryDao.deletePathTree(projectId, fromRel, "$fromRel/%")
      syncProjectIndexLocked(projectId, source, emitEvents = false)
      val updated = fileEntryDao.getByPath(projectId, toRel)
        ?: error("Moved entry missing from index: $toRel")
      eventBus.emit(
        type = if (isRename) EventType.FILE_RENAMED else EventType.FILE_MOVED,
        source = source,
        summary = "${if (isRename) "Renamed" else "Moved"} $fromRel -> $toRel",
        projectId = projectId,
        resourceId = updated.id,
        revision = updated.revision,
        payload = mapOf("from" to fromRel, "to" to toRel),
      )
      updated
    }
  }

  suspend fun deletePath(
    projectId: String,
    relativePath: String,
    source: EventSource,
  ): Boolean = withContext(Dispatchers.IO) {
    fsMutex.withLock {
      val target = resolveSafePath(projectId, relativePath)
      val normRel = relativePathOf(projectId, target)
      require(normRel.isNotEmpty()) { "Refusing to delete project root via deletePath" }
      if (!target.exists()) return@withContext false
      val deleted = if (target.isDirectory) target.deleteRecursively() else target.delete()
      if (deleted) {
        fileEntryDao.deletePathTree(projectId, normRel, "$normRel/%")
        eventBus.emit(
          type = EventType.FILE_DELETED,
          source = source,
          summary = "Deleted $normRel",
          projectId = projectId,
          resourceId = normRel,
          payload = mapOf("path" to normRel),
        )
      }
      deleted
    }
  }

  suspend fun searchWorkspace(
    projectId: String,
    query: String,
    maxMatches: Int = 100,
  ): List<SearchMatch> = withContext(Dispatchers.IO) {
    val q = query.trim()
    if (q.isEmpty()) return@withContext emptyList()
    val root = projectDir(projectId)
    val results = mutableListOf<SearchMatch>()
    root.walkTopDown()
      .filter { it.isFile && it.length() <= 2 * 1024 * 1024L }
      .forEach { file ->
        if (results.size >= maxMatches) return@forEach
        val rel = relativePathOf(projectId, file)
        if (rel.contains(q, ignoreCase = true)) {
          results.add(SearchMatch(rel, 0, "[filename match] $rel"))
        }
        if (isTextLike(file.name)) {
          runCatching {
            file.useLines { seq ->
              seq.forEachIndexed { idx, line ->
                if (results.size < maxMatches && line.contains(q, ignoreCase = true)) {
                  results.add(SearchMatch(rel, idx + 1, line.take(160)))
                }
              }
            }
          }
        }
      }
    results
  }

  suspend fun getMetadata(projectId: String, relativePath: String): FileEntryEntity? =
    withContext(Dispatchers.IO) {
      val target = resolveSafePath(projectId, relativePath)
      val normRel = relativePathOf(projectId, target)
      syncProjectIndex(projectId, EventSource.SYSTEM, emitEvents = false)
      fileEntryDao.getByPath(projectId, normRel)
    }

  /**
   * Synchronizes Room FileEntry index with actual files on disk (critical when Chaquopy Python
   * creates, modifies, renames, or deletes files directly using pathlib/os!).
   */
  suspend fun syncProjectIndex(
    projectId: String,
    source: EventSource,
    emitEvents: Boolean = true,
  ): List<String> = withContext(Dispatchers.IO) {
    fsMutex.withLock {
      syncProjectIndexLocked(projectId, source, emitEvents)
    }
  }

  private suspend fun syncProjectIndexLocked(
    projectId: String,
    source: EventSource,
    emitEvents: Boolean,
  ): List<String> {
    val root = projectDir(projectId)
    val existingByPath = fileEntryDao.getByProject(projectId).associateBy { it.relativePath }
    val diskEntries = mutableMapOf<String, FileEntryEntity>()
    val changedPaths = mutableListOf<String>()

    root.walkTopDown()
      .filter { it.canonicalFile != root.canonicalFile }
      .forEach { file ->
        val rel = relativePathOf(projectId, file)
        if (rel.isEmpty() || rel.startsWith("__pycache__") || rel.contains("/__pycache__")) return@forEach
        val isDir = file.isDirectory
        val hash = if (isDir) "" else sha256Hex(file)
        val prev = existingByPath[rel]
        val changed = prev == null || prev.isDirectory != isDir || prev.sha256 != hash || prev.sizeBytes != file.length()
        if (changed) changedPaths.add(rel)
        diskEntries[rel] = FileEntryEntity(
          id = prev?.id ?: IdGenerator.newId(if (isDir) "dir" else "file"),
          projectId = projectId,
          relativePath = rel,
          name = file.name,
          isDirectory = isDir,
          sizeBytes = if (isDir) 0L else file.length(),
          sha256 = hash,
          mimeType = if (isDir) "inode/directory" else guessMimeType(file.name),
          updatedAtMs = if (changed) System.currentTimeMillis() else (prev?.updatedAtMs ?: file.lastModified()),
          lastModifiedBy = if (changed) source.wireName else (prev?.lastModifiedBy ?: source.wireName),
          revision = if (changed) (prev?.revision ?: 0L) + 1L else (prev?.revision ?: 1L),
        )
      }

    val deletedPaths = existingByPath.keys - diskEntries.keys
    deletedPaths.forEach { rel ->
      changedPaths.add(rel)
      fileEntryDao.deletePathTree(projectId, rel, "$rel/%")
    }
    if (diskEntries.isNotEmpty()) {
      fileEntryDao.upsertAll(diskEntries.values.toList())
    }

    if (emitEvents && changedPaths.isNotEmpty()) {
      eventBus.emit(
        type = EventType.FILE_UPDATED,
        source = source,
        summary = "${changedPaths.size} workspace path(s) synced (${changedPaths.take(3).joinToString()})",
        projectId = projectId,
        payload = mapOf("changedPaths" to changedPaths.joinToString(",")),
      )
    }
    return changedPaths
  }

  private suspend fun indexParentDirectories(projectId: String, normRel: String, source: EventSource) {
    val parts = normRel.split('/').dropLast(1)
    var acc = ""
    for (part in parts) {
      acc = if (acc.isEmpty()) part else "$acc/$part"
      if (fileEntryDao.getByPath(projectId, acc) == null) {
        fileEntryDao.upsert(
          FileEntryEntity(
            id = IdGenerator.newId("dir"),
            projectId = projectId,
            relativePath = acc,
            name = part,
            isDirectory = true,
            sizeBytes = 0L,
            sha256 = "",
            mimeType = "inode/directory",
            updatedAtMs = System.currentTimeMillis(),
            lastModifiedBy = source.wireName,
            revision = 1L,
          )
        )
      }
    }
  }

  suspend fun exportProjectBundle(projectId: String, destZip: File): File = withContext(Dispatchers.IO) {
    val root = projectDir(projectId)
    destZip.parentFile?.mkdirs()
    ZipOutputStream(BufferedOutputStream(FileOutputStream(destZip))).use { zos ->
      root.walkTopDown().filter { it.isFile }.forEach { file ->
        val rel = relativePathOf(projectId, file)
        zos.putNextEntry(ZipEntry(rel))
        FileInputStream(file).use { it.copyTo(zos) }
        zos.closeEntry()
      }
    }
    destZip
  }

  suspend fun importProjectBundle(projectId: String, zipFile: File, source: EventSource): Int =
    withContext(Dispatchers.IO) {
      var count = 0
      ZipInputStream(BufferedInputStream(FileInputStream(zipFile))).use { zis ->
        var entry = zis.nextEntry
        while (entry != null) {
          if (!entry.isDirectory) {
            val safeTarget = resolveSafePath(projectId, entry.name)
            safeTarget.parentFile?.mkdirs()
            FileOutputStream(safeTarget).use { out -> zis.copyTo(out) }
            count++
          }
          zis.closeEntry()
          entry = zis.nextEntry
        }
      }
      syncProjectIndex(projectId, source, emitEvents = true)
      count
    }

  fun computeStorageBreakdown(): StorageBreakdown {
    return StorageBreakdown(
      projectsBytes = dirSize(projectsRoot),
      modelsBytes = dirSize(modelsRoot),
      datasetsBytes = dirSize(datasetsRoot),
      tensorsBytes = dirSize(tensorsRoot),
      experimentsBytes = dirSize(experimentsRoot),
      logsBytes = dirSize(logsRoot),
      cacheBytes = dirSize(tempRoot),
    )
  }

  private fun dirSize(dir: File): Long {
    if (!dir.exists()) return 0L
    return dir.walkTopDown().filter { it.isFile }.sumOf { it.length() }
  }

  fun sha256Hex(bytes: ByteArray): String {
    val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
    return digest.joinToString("") { "%02x".format(it) }
  }

  fun sha256Hex(file: File): String {
    val md = MessageDigest.getInstance("SHA-256")
    val buf = ByteArray(16384)
    FileInputStream(file).use { input ->
      var read = input.read(buf)
      while (read != -1) {
        md.update(buf, 0, read)
        read = input.read(buf)
      }
    }
    return md.digest().joinToString("") { "%02x".format(it) }
  }

  private fun isTextLike(name: String): Boolean {
    val ext = name.substringAfterLast('.', "").lowercase()
    return ext in setOf("py", "json", "csv", "txt", "md", "yaml", "yml", "toml", "ini", "log", "xml")
  }

  private fun guessMimeType(name: String): String = when (name.substringAfterLast('.', "").lowercase()) {
    "py" -> "text/x-python"
    "json" -> "application/json"
    "csv" -> "text/csv"
    "md" -> "text/markdown"
    "txt" -> "text/plain"
    "npy", "npz" -> "application/x-numpy"
    "png" -> "image/png"
    "jpg", "jpeg" -> "image/jpeg"
    "mp4", "mkv", "webm" -> "video/mp4"
    "wav", "m4a", "ogg" -> "audio/wav"
    "zip" -> "application/zip"
    else -> "application/octet-stream"
  }
}
