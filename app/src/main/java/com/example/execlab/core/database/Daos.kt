package com.example.execlab.core.database

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
interface ProjectDao {
  @Query("SELECT * FROM projects ORDER BY updatedAtMs DESC")
  fun observeAll(): Flow<List<ProjectEntity>>

  @Query("SELECT * FROM projects ORDER BY updatedAtMs DESC")
  suspend fun getAll(): List<ProjectEntity>

  @Query("SELECT * FROM projects WHERE id = :id")
  suspend fun getById(id: String): ProjectEntity?

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsert(entity: ProjectEntity)

  @Query("DELETE FROM projects WHERE id = :id")
  suspend fun deleteById(id: String)
}

@Dao
interface FileEntryDao {
  @Query("SELECT * FROM file_entries WHERE projectId = :projectId ORDER BY isDirectory DESC, relativePath ASC")
  fun observeByProject(projectId: String): Flow<List<FileEntryEntity>>

  @Query("SELECT * FROM file_entries WHERE projectId = :projectId ORDER BY isDirectory DESC, relativePath ASC")
  suspend fun getByProject(projectId: String): List<FileEntryEntity>

  @Query("SELECT * FROM file_entries WHERE projectId = :projectId AND relativePath = :relativePath")
  suspend fun getByPath(projectId: String, relativePath: String): FileEntryEntity?

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsert(entity: FileEntryEntity)

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsertAll(entities: List<FileEntryEntity>)

  @Query("DELETE FROM file_entries WHERE projectId = :projectId")
  suspend fun deleteByProject(projectId: String)

  @Query("DELETE FROM file_entries WHERE projectId = :projectId AND (relativePath = :relativePath OR relativePath LIKE :prefix)")
  suspend fun deletePathTree(projectId: String, relativePath: String, prefix: String)
}

@Dao
interface ModelDao {
  @Query("SELECT * FROM models ORDER BY importedAtMs DESC")
  fun observeAll(): Flow<List<ModelEntity>>

  @Query("SELECT * FROM models ORDER BY importedAtMs DESC")
  suspend fun getAll(): List<ModelEntity>

  @Query("SELECT * FROM models WHERE id = :id")
  suspend fun getById(id: String): ModelEntity?

  @Query("SELECT * FROM models WHERE name = :name LIMIT 1")
  suspend fun getByName(name: String): ModelEntity?

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsert(entity: ModelEntity)

  @Query("DELETE FROM models WHERE id = :id")
  suspend fun deleteById(id: String)
}

@Dao
interface TensorDao {
  @Query("SELECT * FROM tensors ORDER BY createdAtMs DESC")
  fun observeAll(): Flow<List<TensorEntity>>

  @Query("SELECT * FROM tensors WHERE id = :id")
  suspend fun getById(id: String): TensorEntity?

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsert(entity: TensorEntity)

  @Query("DELETE FROM tensors WHERE id = :id")
  suspend fun deleteById(id: String)
}

@Dao
interface DatasetDao {
  @Query("SELECT * FROM datasets ORDER BY updatedAtMs DESC")
  fun observeAll(): Flow<List<DatasetEntity>>

  @Query("SELECT * FROM datasets WHERE id = :id")
  suspend fun getById(id: String): DatasetEntity?

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsert(entity: DatasetEntity)

  @Query("DELETE FROM datasets WHERE id = :id")
  suspend fun deleteById(id: String)
}

@Dao
interface ExperimentDao {
  @Query("SELECT * FROM experiments ORDER BY createdAtMs DESC")
  fun observeAll(): Flow<List<ExperimentEntity>>

  @Query("SELECT * FROM experiments WHERE id = :id")
  suspend fun getById(id: String): ExperimentEntity?

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsert(entity: ExperimentEntity)

  @Query("DELETE FROM experiments WHERE id = :id")
  suspend fun deleteById(id: String)
}

@Dao
interface BenchmarkDao {
  @Query("SELECT * FROM benchmarks ORDER BY createdAtMs DESC")
  fun observeAll(): Flow<List<BenchmarkEntity>>

  @Query("SELECT * FROM benchmarks WHERE modelId = :modelId ORDER BY createdAtMs DESC")
  suspend fun getForModel(modelId: String): List<BenchmarkEntity>

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsert(entity: BenchmarkEntity)
}

@Dao
interface JobDao {
  @Query("SELECT * FROM jobs ORDER BY startedAtMs DESC")
  fun observeAll(): Flow<List<JobEntity>>

  @Query("SELECT * FROM jobs WHERE id = :id")
  suspend fun getById(id: String): JobEntity?

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsert(entity: JobEntity)
}

@Dao
interface AuditEventDao {
  @Query("SELECT * FROM audit_events ORDER BY timestampMs DESC LIMIT 250")
  fun observeRecent(): Flow<List<AuditEventEntity>>

  @Query("SELECT * FROM audit_events ORDER BY timestampMs DESC LIMIT :limit")
  suspend fun getRecent(limit: Int): List<AuditEventEntity>

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun insert(entity: AuditEventEntity)
}

@Dao
interface McpRequestLogDao {
  @Query("SELECT * FROM mcp_request_logs ORDER BY timestampMs DESC LIMIT 200")
  fun observeRecent(): Flow<List<McpRequestLogEntity>>

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun insert(entity: McpRequestLogEntity)
}

@Dao
interface PythonSessionDao {
  @Query("SELECT * FROM python_sessions ORDER BY updatedAtMs DESC")
  fun observeAll(): Flow<List<PythonSessionEntity>>

  @Query("SELECT * FROM python_sessions WHERE id = :id")
  suspend fun getById(id: String): PythonSessionEntity?

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsert(entity: PythonSessionEntity)

  @Query("DELETE FROM python_sessions WHERE id = :id")
  suspend fun deleteById(id: String)
}

@Dao
interface WorkflowDao {
  @Query("SELECT * FROM workflows ORDER BY updatedAtMs DESC")
  fun observeAll(): Flow<List<WorkflowEntity>>

  @Query("SELECT * FROM workflows WHERE id = :id")
  suspend fun getById(id: String): WorkflowEntity?

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsert(entity: WorkflowEntity)
}

@Dao
interface TrainingModelDao {
  @Query("SELECT * FROM training_models ORDER BY updatedAtMs DESC")
  fun observeAll(): Flow<List<TrainingModelEntity>>

  @Query("SELECT * FROM training_models ORDER BY updatedAtMs DESC")
  suspend fun getAll(): List<TrainingModelEntity>

  @Query("SELECT * FROM training_models WHERE id = :id")
  suspend fun getById(id: String): TrainingModelEntity?

  @Query("SELECT * FROM training_models WHERE name = :name LIMIT 1")
  suspend fun getByName(name: String): TrainingModelEntity?

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsert(entity: TrainingModelEntity)

  @Query("DELETE FROM training_models WHERE id = :id")
  suspend fun deleteById(id: String)
}

@Dao
interface TrainingJobDao {
  @Query("SELECT * FROM training_jobs ORDER BY startedAtMs DESC")
  fun observeAll(): Flow<List<TrainingJobEntity>>

  @Query("SELECT * FROM training_jobs ORDER BY startedAtMs DESC")
  suspend fun getAll(): List<TrainingJobEntity>

  @Query("SELECT * FROM training_jobs WHERE id = :id")
  suspend fun getById(id: String): TrainingJobEntity?

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsert(entity: TrainingJobEntity)
}

@Dao
interface TrainingCheckpointDao {
  @Query("SELECT * FROM training_checkpoints ORDER BY createdAtMs DESC")
  fun observeAll(): Flow<List<TrainingCheckpointEntity>>

  @Query("SELECT * FROM training_checkpoints WHERE trainingModelId = :modelId ORDER BY createdAtMs DESC")
  suspend fun getForModel(modelId: String): List<TrainingCheckpointEntity>

  @Query("SELECT * FROM training_checkpoints WHERE id = :id")
  suspend fun getById(id: String): TrainingCheckpointEntity?

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsert(entity: TrainingCheckpointEntity)

  @Query("DELETE FROM training_checkpoints WHERE id = :id")
  suspend fun deleteById(id: String)
}

