package com.example.execlab.feature.training

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.execlab.core.database.TrainingCheckpointEntity
import com.example.execlab.feature.workspace.StatusPill
import com.example.execlab.feature.workspace.StudioCard
import com.example.execlab.training.EpochMetricPoint

@Composable
fun DualMetricChartCard(
  title: String,
  primaryLabel: String,
  secondaryLabel: String,
  primaryValues: List<Double>,
  secondaryValues: List<Double>,
  primaryColor: Color,
  secondaryColor: Color,
  modifier: Modifier = Modifier,
) {
  val gridColor = MaterialTheme.colorScheme.outlineVariant
  StudioCard(modifier = modifier) {
    Row(
      modifier = Modifier.fillMaxWidth(),
      horizontalArrangement = Arrangement.SpaceBetween,
      verticalAlignment = Alignment.CenterVertically,
    ) {
      Text(title, style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.onSurface)
      Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        StatusPill(label = primaryLabel, color = primaryColor)
        StatusPill(label = secondaryLabel, color = secondaryColor)
      }
    }
    if (primaryValues.isEmpty() && secondaryValues.isEmpty()) {
      Text(
        "No epochs executed yet — run training to record live metrics.",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    } else {
      val allVals = primaryValues + secondaryValues
      val minV = allVals.minOrNull() ?: 0.0
      val maxV = allVals.maxOrNull() ?: 1.0
      val span = (maxV - minV).takeIf { it > 1e-9 } ?: 1.0
      val count = maxOf(primaryValues.size, secondaryValues.size)

      Canvas(
        modifier = Modifier
          .fillMaxWidth()
          .height(104.dp),
      ) {
        drawLine(gridColor, Offset(0f, size.height - 2f), Offset(size.width, size.height - 2f), 1f)
        drawLine(gridColor, Offset(0f, 2f), Offset(0f, size.height - 2f), 1f)

        fun drawSeries(vals: List<Double>, color: Color) {
          if (vals.isEmpty()) return
          val stepX = if (count > 1) size.width / (count - 1) else size.width
          var prev: Offset? = null
          vals.forEachIndexed { idx, v ->
            val ratio = ((v - minV) / span).toFloat().coerceIn(0f, 1f)
            val pt = Offset(idx * stepX, size.height - 5f - ratio * (size.height - 10f))
            prev?.let { p -> drawLine(color = color, start = p, end = pt, strokeWidth = 3f) }
            drawCircle(color = color, radius = 3.5f, center = pt)
            prev = pt
          }
        }
        drawSeries(primaryValues, primaryColor)
        drawSeries(secondaryValues, secondaryColor)
      }
      val latestP = primaryValues.lastOrNull()?.let { "%.4f".format(it) } ?: "—"
      val latestS = secondaryValues.lastOrNull()?.let { "%.4f".format(it) } ?: "—"
      Text(
        "Epochs: $count  •  $primaryLabel: $latestP  •  $secondaryLabel: $latestS",
        style = MaterialTheme.typography.labelSmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
      )
    }
  }
}

@Composable
fun CheckpointHistoryCard(
  checkpoints: List<TrainingCheckpointEntity>,
  onLoadCheckpoint: (String) -> Unit,
  onEvaluateCheckpoint: (String) -> Unit,
  onSelectForExport: (String) -> Unit,
) {
  StudioCard {
    Text(
      "Checkpoint History (${checkpoints.size})",
      style = MaterialTheme.typography.titleSmall,
      color = MaterialTheme.colorScheme.onSurface,
    )
    if (checkpoints.isEmpty()) {
      Text(
        "No checkpoints saved yet. Checkpoints are stored separately from exported .pte deployment artifacts.",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    } else {
      checkpoints.take(8).forEach { ckpt ->
        StudioCard(
          borderColor = if (ckpt.isBest) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.outlineVariant,
        ) {
          Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Column(modifier = Modifier.weight(1f)) {
              Text(
                "Epoch ${ckpt.epoch} • ${ckpt.id}",
                style = MaterialTheme.typography.labelMedium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
              )
              Text(
                "train_loss=${"%.4f".format(ckpt.trainLoss)} • val_loss=${"%.4f".format(ckpt.valLoss)} • val_acc=${"%.1f".format(ckpt.valAccuracy * 100)}%",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
              Text(
                "Format: ${ckpt.format} (${ckpt.parameterCount} params)",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
            }
            if (ckpt.isBest) {
              StatusPill(label = "BEST", color = MaterialTheme.colorScheme.secondary)
            }
          }
          Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            OutlinedButton(onClick = { onLoadCheckpoint(ckpt.id) }) {
              Text("Load", style = MaterialTheme.typography.labelSmall)
            }
            OutlinedButton(onClick = { onEvaluateCheckpoint(ckpt.id) }) {
              Text("Eval Test", style = MaterialTheme.typography.labelSmall)
            }
            Button(onClick = { onSelectForExport(ckpt.id) }) {
              Text("Export", style = MaterialTheme.typography.labelSmall)
            }
          }
        }
      }
    }
  }
}

fun buildHistoryLossAndAcc(history: List<EpochMetricPoint>): Pair<Pair<List<Double>, List<Double>>, Pair<List<Double>, List<Double>>> {
  val tLoss = history.map { it.trainLoss }
  val vLoss = history.map { it.valLoss }
  val tAcc = history.map { it.trainAccuracy }
  val vAcc = history.map { it.valAccuracy }
  return (tLoss to vLoss) to (tAcc to vAcc)
}
