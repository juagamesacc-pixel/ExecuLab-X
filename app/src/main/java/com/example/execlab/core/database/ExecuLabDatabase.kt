package com.example.execlab.core.database

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase
import androidx.room.migration.Migration
import androidx.sqlite.db.SupportSQLiteDatabase

@Database(
  entities = [
    ProjectEntity::class,
    FileEntryEntity::class,
    ModelEntity::class,
    TensorEntity::class,
    DatasetEntity::class,
    ExperimentEntity::class,
    BenchmarkEntity::class,
    JobEntity::class,
    AuditEventEntity::class,
    McpRequestLogEntity::class,
    PythonSessionEntity::class,
    WorkflowEntity::class,
    TrainingModelEntity::class,
    TrainingJobEntity::class,
    TrainingCheckpointEntity::class,
  ],
  version = 3,
  exportSchema = false,
)
abstract class ExecuLabDatabase : RoomDatabase() {
  abstract fun projectDao(): ProjectDao
  abstract fun fileEntryDao(): FileEntryDao
  abstract fun modelDao(): ModelDao
  abstract fun tensorDao(): TensorDao
  abstract fun datasetDao(): DatasetDao
  abstract fun experimentDao(): ExperimentDao
  abstract fun benchmarkDao(): BenchmarkDao
  abstract fun jobDao(): JobDao
  abstract fun auditEventDao(): AuditEventDao
  abstract fun mcpRequestLogDao(): McpRequestLogDao
  abstract fun pythonSessionDao(): PythonSessionDao
  abstract fun workflowDao(): WorkflowDao
  abstract fun trainingModelDao(): TrainingModelDao
  abstract fun trainingJobDao(): TrainingJobDao
  abstract fun trainingCheckpointDao(): TrainingCheckpointDao

  companion object {
    @Volatile private var instance: ExecuLabDatabase? = null

    val MIGRATION_1_2 = object : Migration(1, 2) {
      override fun migrate(db: SupportSQLiteDatabase) {
        db.execSQL("ALTER TABLE experiments ADD COLUMN datasetId TEXT")
        db.execSQL("ALTER TABLE experiments ADD COLUMN scriptPath TEXT")
        db.execSQL("ALTER TABLE experiments ADD COLUMN configJson TEXT NOT NULL DEFAULT '{}'")
        db.execSQL("ALTER TABLE experiments ADD COLUMN parametersJson TEXT NOT NULL DEFAULT '{}'")
        db.execSQL("ALTER TABLE experiments ADD COLUMN logsText TEXT NOT NULL DEFAULT ''")
        db.execSQL("ALTER TABLE experiments ADD COLUMN runtimeInfoJson TEXT NOT NULL DEFAULT '{}'")
      }
    }

    val MIGRATION_2_3 = object : Migration(2, 3) {
      override fun migrate(db: SupportSQLiteDatabase) {
        db.execSQL(
          """
          CREATE TABLE IF NOT EXISTS training_models (
            id TEXT NOT NULL PRIMARY KEY,
            projectId TEXT NOT NULL,
            name TEXT NOT NULL,
            framework TEXT NOT NULL,
            architectureType TEXT NOT NULL,
            inputDim INTEGER NOT NULL,
            outputDim INTEGER NOT NULL,
            layersJson TEXT NOT NULL,
            lossFunction TEXT NOT NULL,
            optimizerType TEXT NOT NULL,
            pythonDefinitionCode TEXT NOT NULL,
            parameterCount INTEGER NOT NULL,
            status TEXT NOT NULL,
            latestCheckpointId TEXT,
            exportedPteModelId TEXT,
            notes TEXT NOT NULL,
            createdAtMs INTEGER NOT NULL,
            updatedAtMs INTEGER NOT NULL,
            revision INTEGER NOT NULL
          )
          """.trimIndent()
        )
        db.execSQL(
          """
          CREATE TABLE IF NOT EXISTS training_jobs (
            id TEXT NOT NULL PRIMARY KEY,
            projectId TEXT NOT NULL,
            trainingModelId TEXT NOT NULL,
            datasetId TEXT NOT NULL,
            enginePath TEXT NOT NULL,
            status TEXT NOT NULL,
            featureColumnsJson TEXT NOT NULL,
            labelColumn TEXT NOT NULL,
            splitConfigJson TEXT NOT NULL,
            hyperparamsJson TEXT NOT NULL,
            currentEpoch INTEGER NOT NULL,
            totalEpochs INTEGER NOT NULL,
            currentBatch INTEGER NOT NULL,
            totalBatches INTEGER NOT NULL,
            currentLr REAL NOT NULL,
            trainLoss REAL NOT NULL,
            valLoss REAL NOT NULL,
            trainAccuracy REAL NOT NULL,
            valAccuracy REAL NOT NULL,
            bestValLoss REAL NOT NULL,
            metricsHistoryJson TEXT NOT NULL,
            logsText TEXT NOT NULL,
            errorTraceback TEXT NOT NULL,
            durationMs INTEGER NOT NULL,
            datasetInfoJson TEXT NOT NULL,
            startedAtMs INTEGER NOT NULL,
            updatedAtMs INTEGER NOT NULL,
            endedAtMs INTEGER
          )
          """.trimIndent()
        )
        db.execSQL(
          """
          CREATE TABLE IF NOT EXISTS training_checkpoints (
            id TEXT NOT NULL PRIMARY KEY,
            projectId TEXT NOT NULL,
            trainingModelId TEXT NOT NULL,
            trainingJobId TEXT NOT NULL,
            epoch INTEGER NOT NULL,
            weightsFilePath TEXT NOT NULL,
            format TEXT NOT NULL,
            trainLoss REAL NOT NULL,
            valLoss REAL NOT NULL,
            valAccuracy REAL NOT NULL,
            parameterCount INTEGER NOT NULL,
            metricsSnapshotJson TEXT NOT NULL,
            isBest INTEGER NOT NULL,
            createdAtMs INTEGER NOT NULL
          )
          """.trimIndent()
        )
      }
    }

    fun getInstance(context: Context): ExecuLabDatabase {
      return instance ?: synchronized(this) {
        instance ?: Room.databaseBuilder(
          context.applicationContext,
          ExecuLabDatabase::class.java,
          "execlab_x.db",
        )
          .addMigrations(MIGRATION_1_2, MIGRATION_2_3)
          .build()
          .also { instance = it }
      }
    }
  }
}
