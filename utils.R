theme_set(theme_minimal())

figure_dir <- "figures"
dir.create(figure_dir, showWarnings = FALSE, recursive = TRUE)

save_figure <- function(plot, filename,
                        width = 10, height = 7) {
  plot <- plot +
    theme(
      plot.background = element_blank(),
      panel.background = element_blank(),
      legend.background = element_blank(),
      legend.box.background = element_blank(),
      legend.key = element_blank()
    )

  ggsave(
    filename = file.path(figure_dir, filename),
    plot = plot,
    device = svglite::svglite,
    width = width,
    height = height,
    bg = "transparent"
  )
}
