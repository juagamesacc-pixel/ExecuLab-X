package com.example.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.unit.dp

private val ExecuLabDarkScheme = darkColorScheme(
  primary = AccentCyan,
  onPrimary = StudioBg,
  primaryContainer = AccentCyanMuted,
  onPrimaryContainer = AccentCyan,
  secondary = AccentEmerald,
  onSecondary = StudioBg,
  secondaryContainer = AccentEmeraldMuted,
  onSecondaryContainer = AccentEmerald,
  tertiary = AccentAmber,
  onTertiary = StudioBg,
  tertiaryContainer = AccentAmberMuted,
  onTertiaryContainer = AccentAmber,
  error = AccentRose,
  onError = StudioBg,
  errorContainer = AccentRoseMuted,
  onErrorContainer = AccentRose,
  background = StudioBg,
  onBackground = StudioTextPrimary,
  surface = StudioSurface,
  onSurface = StudioTextPrimary,
  surfaceVariant = StudioSurfaceElevated,
  onSurfaceVariant = StudioTextSecondary,
  surfaceContainerLowest = StudioBg,
  surfaceContainerLow = StudioSurface,
  surfaceContainer = StudioSurfaceElevated,
  surfaceContainerHigh = StudioSurfaceHighest,
  outline = StudioBorder,
  outlineVariant = StudioBorderSubtle,
)

private val ExecuLabShapes = Shapes(
  extraSmall = RoundedCornerShape(4.dp),
  small = RoundedCornerShape(6.dp),
  medium = RoundedCornerShape(8.dp),
  large = RoundedCornerShape(12.dp),
)

@Composable
fun ExecuLabTheme(content: @Composable () -> Unit) {
  MaterialTheme(
    colorScheme = ExecuLabDarkScheme,
    typography = ExecuLabTypography,
    shapes = ExecuLabShapes,
    content = content,
  )
}
