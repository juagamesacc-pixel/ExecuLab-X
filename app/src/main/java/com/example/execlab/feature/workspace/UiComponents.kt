package com.example.execlab.feature.workspace

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Sync
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.OffsetMapping
import androidx.compose.ui.text.input.TransformedText
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.execlab.core.events.SyncBadgeState
import kotlin.math.sqrt

@Composable
fun StudioCard(
  modifier: Modifier = Modifier,
  borderColor: Color = MaterialTheme.colorScheme.outline,
  containerColor: Color = MaterialTheme.colorScheme.surfaceVariant,
  content: @Composable ColumnScope.() -> Unit,
) {
  Surface(
    modifier = modifier.fillMaxWidth(),
    shape = MaterialTheme.shapes.medium,
    color = containerColor,
    border = BorderStroke(1.dp, borderColor),
  ) {
    Column(
      modifier = Modifier.padding(12.dp),
      verticalArrangement = Arrangement.spacedBy(8.dp),
      content = content,
    )
  }
}

@Composable
fun SectionHeader(
  title: String,
  subtitle: String? = null,
  icon: ImageVector? = null,
  trailing: (@Composable () -> Unit)? = null,
) {
  Row(
    modifier = Modifier.fillMaxWidth(),
    verticalAlignment = Alignment.CenterVertically,
    horizontalArrangement = Arrangement.SpaceBetween,
  ) {
    Row(
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.spacedBy(8.dp),
      modifier = Modifier.weight(1f),
    ) {
      if (icon != null) {
        Icon(
          imageVector = icon,
          contentDescription = title,
          tint = MaterialTheme.colorScheme.primary,
          modifier = Modifier.size(18.dp),
        )
      }
      Column {
        Text(
          text = title,
          style = MaterialTheme.typography.titleMedium,
          color = MaterialTheme.colorScheme.onBackground,
          maxLines = 1,
          overflow = TextOverflow.Ellipsis,
        )
        if (!subtitle.isNullOrBlank()) {
          Text(
            text = subtitle,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
          )
        }
      }
    }
    if (trailing != null) {
      trailing()
    }
  }
}

@Composable
fun StatusPill(
  label: String,
  color: Color,
  modifier: Modifier = Modifier,
  onClick: (() -> Unit)? = null,
) {
  val shape = RoundedCornerShape(4.dp)
  val mod = modifier
    .clip(shape)
    .background(color.copy(alpha = 0.14f))
    .border(1.dp, color.copy(alpha = 0.45f), shape)
    .let { if (onClick != null) it.clickable(onClick = onClick) else it }
    .padding(horizontal = 7.dp, vertical = 3.dp)

  Row(
    modifier = mod,
    verticalAlignment = Alignment.CenterVertically,
    horizontalArrangement = Arrangement.spacedBy(5.dp),
  ) {
    Box(
      modifier = Modifier
        .size(6.dp)
        .clip(CircleShape)
        .background(color),
    )
    Text(
      text = label,
      style = MaterialTheme.typography.labelMedium,
      color = color,
      maxLines = 1,
      overflow = TextOverflow.Ellipsis,
    )
  }
}

@Composable
fun SyncBanner(
  badge: SyncBadgeState?,
  onDismiss: () -> Unit,
) {
  AnimatedVisibility(visible = badge != null && badge.label.isNotBlank()) {
    if (badge != null) {
      Surface(
        modifier = Modifier
          .fillMaxWidth()
          .testTag("live_sync_banner"),
        color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.7f),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.5f)),
        shape = MaterialTheme.shapes.small,
      ) {
        Row(
          modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Icon(
            imageVector = Icons.Outlined.Sync,
            contentDescription = "Live synchronization update",
            tint = MaterialTheme.colorScheme.primary,
            modifier = Modifier.size(16.dp),
          )
          Spacer(Modifier.width(8.dp))
          Text(
            text = badge.label,
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onPrimaryContainer,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f),
          )
          IconButton(
            onClick = onDismiss,
            modifier = Modifier.minimumInteractiveComponentSize().size(28.dp),
          ) {
            Icon(
              imageVector = Icons.Outlined.Close,
              contentDescription = "Dismiss sync notice",
              tint = MaterialTheme.colorScheme.primary,
              modifier = Modifier.size(14.dp),
            )
          }
        }
      }
    }
  }
}

@Composable
fun EmptyStudioState(
  icon: ImageVector,
  title: String,
  hint: String,
  modifier: Modifier = Modifier,
) {
  StudioCard(modifier = modifier) {
    Row(
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
      Icon(
        imageVector = icon,
        contentDescription = title,
        tint = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.size(24.dp),
      )
      Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(title, style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.onSurface)
        Text(hint, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
      }
    }
  }
}

@Composable
fun TensorHistogramCanvas(
  bins: List<Int>,
  modifier: Modifier = Modifier,
) {
  val barColor = MaterialTheme.colorScheme.primary
  val gridColor = MaterialTheme.colorScheme.outlineVariant
  Canvas(
    modifier = modifier
      .fillMaxWidth()
      .height(72.dp),
  ) {
    drawLine(gridColor, Offset(0f, size.height - 1f), Offset(size.width, size.height - 1f), 1f)
    if (bins.isEmpty()) return@Canvas
    val maxBin = (bins.maxOrNull() ?: 1).coerceAtLeast(1)
    val gap = 4f
    val barW = ((size.width - gap * (bins.size - 1)) / bins.size).coerceAtLeast(2f)
    bins.forEachIndexed { idx, count ->
      val ratio = count.toFloat() / maxBin
      val h = (size.height - 6f) * ratio
      val x = idx * (barW + gap)
      drawRect(
        color = barColor.copy(alpha = 0.78f),
        topLeft = Offset(x, size.height - h - 2f),
        size = Size(barW, h.coerceAtLeast(2f)),
      )
    }
  }
}

@Composable
fun TensorHeatmapCanvas(
  values: List<Double>,
  modifier: Modifier = Modifier,
) {
  val highColor = MaterialTheme.colorScheme.primary
  val lowColor = MaterialTheme.colorScheme.surfaceContainerLowest
  val negColor = MaterialTheme.colorScheme.error
  Canvas(
    modifier = modifier
      .fillMaxWidth()
      .height(88.dp),
  ) {
    if (values.isEmpty()) return@Canvas
    val count = values.size.coerceAtMost(64)
    val cols = sqrt(count.toDouble()).toInt().coerceIn(4, 16)
    val rows = ((count + cols - 1) / cols).coerceAtLeast(1)
    val minV = values.take(count).minOrNull() ?: 0.0
    val maxV = values.take(count).maxOrNull() ?: 1.0
    val span = (maxV - minV).takeIf { it > 1e-9 } ?: 1.0
    val cellW = size.width / cols
    val cellH = size.height / rows

    for (i in 0 until count) {
      val r = i / cols
      val c = i % cols
      val v = values[i]
      val norm = ((v - minV) / span).toFloat().coerceIn(0f, 1f)
      val color = if (v < 0.0) {
        negColor.copy(alpha = 0.25f + 0.65f * (1f - norm))
      } else {
        Color(
          red = lowColor.red + (highColor.red - lowColor.red) * norm,
          green = lowColor.green + (highColor.green - lowColor.green) * norm,
          blue = lowColor.blue + (highColor.blue - lowColor.blue) * norm,
          alpha = 1f,
        )
      }
      drawRect(
        color = color,
        topLeft = Offset(c * cellW + 1f, r * cellH + 1f),
        size = Size((cellW - 2f).coerceAtLeast(1f), (cellH - 2f).coerceAtLeast(1f)),
      )
    }
  }
}

class PythonSyntaxTransformation(
  private val keywordColor: Color,
  private val stringColor: Color,
  private val commentColor: Color,
  private val numberColor: Color,
  private val builtinColor: Color,
) : VisualTransformation {
  private val keywords = Regex("\\b(import|from|as|def|class|return|if|elif|else|for|while|in|try|except|finally|with|True|False|None|and|or|not|pass|break|continue|lambda|yield|async|await)\\b")
  private val builtins = Regex("\\b(print|len|range|int|float|str|list|dict|set|tuple|bool|open|type|isinstance|np|execlab)\\b")
  private val numbers = Regex("\\b\\d+(\\.\\d+)?\\b")
  private val strings = Regex("(\"[^\"\\n]*\"|'[^'\\n]*')")
  private val comments = Regex("#[^\\n]*")

  override fun filter(text: AnnotatedString): TransformedText {
    val src = text.text
    val highlighted = buildAnnotatedString {
      append(src)
      keywords.findAll(src).forEach { m ->
        addStyle(SpanStyle(color = keywordColor, fontWeight = FontWeight.SemiBold), m.range.first, m.range.last + 1)
      }
      builtins.findAll(src).forEach { m ->
        addStyle(SpanStyle(color = builtinColor), m.range.first, m.range.last + 1)
      }
      numbers.findAll(src).forEach { m ->
        addStyle(SpanStyle(color = numberColor), m.range.first, m.range.last + 1)
      }
      strings.findAll(src).forEach { m ->
        addStyle(SpanStyle(color = stringColor), m.range.first, m.range.last + 1)
      }
      comments.findAll(src).forEach { m ->
        addStyle(SpanStyle(color = commentColor), m.range.first, m.range.last + 1)
      }
    }
    return TransformedText(highlighted, OffsetMapping.Identity)
  }
}

@Composable
fun PythonChartCanvas(
  title: String,
  kind: String,
  values: List<Double>,
  labels: List<String>,
  modifier: Modifier = Modifier,
) {
  val lineColor = MaterialTheme.colorScheme.primary
  val barColor = MaterialTheme.colorScheme.secondary
  val gridColor = MaterialTheme.colorScheme.outlineVariant
  StudioCard(modifier = modifier) {
    Text(
      "$title (${values.size} pts • $kind)",
      style = MaterialTheme.typography.titleSmall,
      color = MaterialTheme.colorScheme.primary,
    )
    if (values.isEmpty()) {
      Text("Empty series", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    } else {
      val minV = values.minOrNull() ?: 0.0
      val maxV = values.maxOrNull() ?: 1.0
      val span = (maxV - minV).takeIf { it > 1e-9 } ?: 1.0
      Canvas(
        modifier = Modifier
          .fillMaxWidth()
          .height(96.dp),
      ) {
        drawLine(gridColor, Offset(0f, size.height - 2f), Offset(size.width, size.height - 2f), 1f)
        drawLine(gridColor, Offset(0f, 2f), Offset(0f, size.height - 2f), 1f)
        if (kind.equals("bar", ignoreCase = true)) {
          val gap = 4f
          val barW = ((size.width - gap * (values.size - 1)) / values.size).coerceAtLeast(2f)
          values.forEachIndexed { i, v ->
            val ratio = ((v - minV) / span).toFloat().coerceIn(0f, 1f)
            val h = (size.height - 8f) * ratio
            drawRect(
              color = barColor.copy(alpha = 0.8f),
              topLeft = Offset(i * (barW + gap), size.height - h - 2f),
              size = Size(barW, h.coerceAtLeast(2f)),
            )
          }
        } else {
          val stepX = if (values.size > 1) size.width / (values.size - 1) else size.width
          var prev: Offset? = null
          values.forEachIndexed { i, v ->
            val ratio = ((v - minV) / span).toFloat().coerceIn(0f, 1f)
            val pt = Offset(i * stepX, size.height - 4f - ratio * (size.height - 8f))
            prev?.let { p ->
              drawLine(color = lineColor, start = p, end = pt, strokeWidth = 3f)
            }
            drawCircle(color = barColor, radius = 4f, center = pt)
            prev = pt
          }
        }
      }
      Text(
        "min=${"%.3f".format(minV)}  max=${"%.3f".format(maxV)}  labels=${labels.take(5).joinToString()}",
        style = MaterialTheme.typography.labelSmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
      )
    }
  }
}

fun formatBytes(bytes: Long): String {
  if (bytes < 1024L) return "$bytes B"
  val kb = bytes / 1024.0
  if (kb < 1024.0) return "${"%.1f".format(kb)} KB"
  val mb = kb / 1024.0
  return "${"%.2f".format(mb)} MB"
}
