# =====================================================================
# 全书统一 ggplot2 视觉主题（配合 ragg_png 自动适配中文字体）
# =====================================================================

library(ggplot2)

theme_stat_lab <- function(base_size = 12) {
  theme_minimal(base_size = base_size) +
    theme(
      plot.title = element_text(face = "bold", size = rel(1.15), margin = margin(b = 4)),
      plot.subtitle = element_text(color = "gray40", size = rel(0.9), margin = margin(b = 10)),
      panel.grid.minor = element_blank(),
      legend.position = "bottom"
    )
}
