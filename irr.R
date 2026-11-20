library(dplyr)
library(ggplot2)
library(irrCAC)
library(boot)

if (!interactive()) pdf(NULL)

args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 2) {
  stop(
    "Please provide at least two file paths as arguments.\n",
    "Usage: Rscript tqa_analysis.R <file1.csv> <file2.csv> [file3.csv ...]"
  )
}

valid_files <- c()
for (f in args) {
  if (file.exists(f)) {
    valid_files <- c(valid_files, f)
  } else {
    warning(sprintf("File not found (skipping): %s", f))
  }
}

num_raters <- length(valid_files)
if (num_raters < 2) {
  stop(
    "At least 2 valid data files are required ",
    "to compute Inter-Rater Reliability."
  )
}

metrics <- c("accuracy", "acceptability", "readability")
df_list <- list()
raw_dfs <- list()

for (i in seq_along(valid_files)) {
  temp <- read.csv(valid_files[i])
  raw_dfs[[i]] <- temp

  for (m in metrics) {
    if (m %in% colnames(temp)) {
      colnames(temp)[colnames(temp) == m] <- paste0(m, "_R", i)
    }
  }

  keep_cols <- c("idiom_id", "treatment", paste0(metrics, "_R", i))
  df_list[[i]] <- temp[, intersect(keep_cols, colnames(temp))]
}

merged_df <- Reduce(
  function(x, y) merge(x, y, by = c("idiom_id", "treatment")),
  df_list
)

if (nrow(merged_df) == 0) {
  stop(
    "No matching (idiom_id, treatment) instances ",
    "found across all provided files."
  )
}

cat(sprintf(
  paste0(
    "\nSuccessfully merged %d raters ",
    "across %d matched translation instances.\n\n"
  ),
  num_raters, nrow(merged_df)
))

plot_data <- do.call(rbind, lapply(metrics, function(m) {
  a <- merged_df[[paste0(m, "_R1")]]
  b <- merged_df[[paste0(m, "_R2")]]

  valid <- !is.na(a) & !is.na(b)
  diff <- abs(a[valid] - b[valid])

  data.frame(
    Metric = m,
    Category = c(
      "Exact agreement",
      "1-point disagreement",
      "2-point disagreement"
    ),
    Proportion = c(
      mean(diff == 0),
      mean(diff == 1),
      mean(diff == 2)
    )
  )
}))

plot_data$Metric <- factor(
  plot_data$Metric,
  levels = c("accuracy", "acceptability", "readability"),
  labels = c("Accuracy", "Acceptability", "Readability")
)

plot_data$Category <- factor(
  plot_data$Category,
  levels = c(
    "Exact agreement",
    "1-point disagreement",
    "2-point disagreement"
  )
)

ggplot(plot_data, aes(x = Metric, y = Proportion, fill = Category)) +
  geom_col(width = 0.65, color = "white") +
  geom_text(
    aes(label = scales::percent(Proportion, accuracy = 1)),
    position = position_stack(vjust = 0.5),
    size = 3.5
  ) +
  scale_fill_brewer(palette = "Set2") +
  scale_y_continuous(
    labels = scales::percent,
    limits = c(0, 1),
    expand = c(0, 0)
  ) +
  labs(
    x = NULL,
    y = "Percentage of paired ratings",
    fill = "Inter-rater agreement"
  ) +
  theme_classic() +
  theme(legend.position = "bottom")

ggsave(
  "agreement_stacked_bar.svg",
  width = 7,
  height = 5,
  device = "svg"
)

cat("\n========================================\n")
cat(sprintf(" INTER-RATER RELIABILITY (GWET'S AC2: %d RATERS)\n", num_raters))
cat("========================================\n")
cat("Using ordinal weights for 1-3 ordinal scale.\n")
cat(
  "Applying Cluster Bootstrap (B=5000) by idiom_id",
  "to correct SE for repeated measures.\n\n"
)

B <- 5000
unique_ids <- unique(merged_df$idiom_id)
set.seed(42)

for (metric in metrics) {
  cat(sprintf("--- %s ---\n", toupper(metric)))

  rater_cols <- paste0(metric, "_R", 1:num_raters)
  rating_mat <- as.matrix(merged_df[, rater_cols, drop = FALSE])
  orig_ac2 <- gwet.ac1.raw(rating_mat,
    weights = "ordinal",
    categ.labels = 1:3
  )$est$coeff.val

  idx_list <- split(seq_len(nrow(rating_mat)), as.character(merged_df$idiom_id))
  cluster_ids <- names(idx_list)

  ac2_stat <- function(ids, i) {
    sampled_rows <- unlist(idx_list[ids[i]], use.names = FALSE)
    boot_mat <- rating_mat[sampled_rows, , drop = FALSE]
    tryCatch(
      gwet.ac1.raw(
        boot_mat,
        weights = "ordinal",
        categ.labels = 1:3
      )$est$coeff.val,
      error = function(e) NA
    )
  }

  bt <- boot(cluster_ids, ac2_stat, R = B, parallel = "multicore", ncpus = 4)
  boot_se <- sd(bt$t[, 1], na.rm = TRUE)
  boot_ci <- quantile(bt$t[, 1], probs = c(0.025, 0.975), na.rm = TRUE)

  cat(sprintf("Original AC2:    %.3f\n", orig_ac2))
  cat(sprintf("Bootstrap SE:    %.3f\n", boot_se))
  cat(sprintf("95%% CI:          [%.3f, %.3f]\n", boot_ci[1], boot_ci[2]))
}

cat("\n========================================\n")
cat(" INDIVIDUAL RATER TQA SUMMARY\n")
cat("========================================\n")

individual_results <- data.frame()

for (i in seq_along(raw_dfs)) {
  rater_df <- raw_dfs[[i]]
  rater_df <- merge(
    rater_df,
    unique(merged_df[, c("idiom_id", "treatment")]),
    by = c("idiom_id", "treatment")
  )
  rater_summary <- aggregate(
    cbind(accuracy, acceptability, readability) ~ treatment,
    data = rater_df,
    FUN = function(x) round(mean(as.numeric(x), na.rm = TRUE), 2)
  )
  rater_summary$Weighted_Average <- round((
    3 * rater_summary$accuracy +
      2 * rater_summary$acceptability +
      1 * rater_summary$readability
  ) / 6, 2)
  rater_summary$Rater <- paste("Rater", i)
  colnames(rater_summary) <- c(
    "Treatment",
    "Accuracy Mean",
    "Acceptability Mean",
    "Readability Mean",
    "Weighted Average",
    "Rater"
  )
  individual_results <- rbind(
    individual_results,
    rater_summary
  )
}

print(individual_results)

cat("\n")
contrast_pairs <- list(c("T2", "T1"), c("T4", "T3"))
key <- paste(merged_df$idiom_id, merged_df$treatment)
for (i in seq_along(raw_dfs)) {
  d <- raw_dfs[[i]]
  d <- d[paste(d$idiom_id, d$treatment) %in% key, ]
  w <- reshape(d[, c("idiom_id", "treatment", "accuracy")],
    idvar = "idiom_id", timevar = "treatment", direction = "wide"
  )
  for (cp in contrast_pairs) {
    # accuracy only; the main analysis found
    # credible RAG-only effect on accuracy alone.
    diff <- w[[paste0("accuracy.", cp[1])]] - w[[paste0("accuracy.", cp[2])]]
    cat(sprintf(
      "Rater %d | %s - %s | mean diff = %.2f | up = %d, tie = %d, down = %d\n",
      i, cp[1], cp[2], mean(diff, na.rm = TRUE),
      sum(diff > 0, na.rm = TRUE), sum(diff == 0, na.rm = TRUE),
      sum(diff < 0, na.rm = TRUE)
    ))
  }
}
