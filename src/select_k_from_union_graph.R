args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 7) {
  stop(paste(
    "Usage: select_k_from_union_graph.R <union_graph.csv.gz> <output_dir>",
    "<cohort> <k_min> <k_max> <es_num_graph.R> <reference_k|NA>"
  ))
}

graph_path <- args[[1]]
output_dir <- args[[2]]
cohort <- args[[3]]
k_min <- as.integer(args[[4]])
k_max <- as.integer(args[[5]])
source(args[[6]])
reference_k <- suppressWarnings(as.integer(args[[7]]))
if (!is.finite(reference_k)) reference_k <- NA_integer_

if (!is.finite(k_min) || !is.finite(k_max) || k_min < 2L || k_max <= k_min) {
  stop("Use integer limits satisfying 2 <= k_min < k_max")
}
if (!is.na(reference_k) && reference_k < 2L) {
  stop("reference_k must be at least 2 or NA")
}
if (!requireNamespace("ggplot2", quietly = TRUE)) stop("R package ggplot2 is required")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

connection <- gzfile(graph_path, open = "rt")
graph <- read.csv(
  connection, row.names = 1, check.names = FALSE,
  stringsAsFactors = FALSE
)
close(connection)
W <- as.matrix(graph)
storage.mode(W) <- "double"
if (nrow(W) != ncol(W)) stop("Final affinity graph is not square")
if (is.null(rownames(W)) || is.null(colnames(W)) || !setequal(rownames(W), colnames(W))) {
  stop("Final affinity graph row and column IDs do not match")
}
W <- W[rownames(W), rownames(W), drop = FALSE]
if (any(!is.finite(W))) stop("Final affinity graph contains nonfinite values")

candidate_k <- seq.int(k_min, min(k_max, nrow(W) - 1L))
if (length(candidate_k) < 3L) stop("At least three candidate K values are required")
estimate <- es.num.graph(W, candidate_k)
scores <- data.frame(k = candidate_k, separation_cost = as.numeric(estimate$value))
scores$is_local_minimum <- FALSE
for (index in 2:(nrow(scores) - 1L)) {
  center <- scores$separation_cost[index]
  left <- scores$separation_cost[index - 1L]
  right <- scores$separation_cost[index + 1L]
  scores$is_local_minimum[index] <-
    center <= left && center <= right && (center < left || center < right)
}

local_rows <- which(scores$is_local_minimum)
score_only_row <- if (length(local_rows)) {
  local_rows[order(scores$separation_cost[local_rows], scores$k[local_rows])][1]
} else {
  order(scores$separation_cost, scores$k)[1]
}

if (length(local_rows) && !is.na(reference_k)) {
  selected_row <- local_rows[
    order(
      abs(scores$k[local_rows] - reference_k),
      scores$separation_cost[local_rows],
      scores$k[local_rows]
    )
  ][1]
  selection_rule <- "interior local minimum nearest to reference K; ties use lower cost"
} else if (length(local_rows)) {
  selected_row <- score_only_row
  selection_rule <- "lowest separation cost among interior local minima"
} else {
  selected_row <- score_only_row
  selection_rule <- "no interior local minimum; global minimum used as fallback"
}

selected_k <- scores$k[selected_row]
scores$selected <- scores$k == selected_k
scores$score_only_suggestion <- scores$k == scores$k[score_only_row]
scores$distance_to_reference_k <- if (is.na(reference_k)) {
  NA_integer_
} else {
  abs(scores$k - reference_k)
}
scores$global_rank <- rank(scores$separation_cost, ties.method = "first")

write.csv(scores, file.path(output_dir, "k_scores.csv"), row.names = FALSE)
selection <- data.frame(
  cohort = cohort,
  source_graph = gsub("\\\\", "/", graph_path),
  patients = nrow(W),
  k_min = min(candidate_k),
  k_max = max(candidate_k),
  reference_k = reference_k,
  local_minima = if (length(local_rows)) paste(scores$k[local_rows], collapse = ";") else "",
  score_only_suggested_k = scores$k[score_only_row],
  suggested_k = selected_k,
  selected_k = selected_k,
  selection_rule = selection_rule,
  stringsAsFactors = FALSE
)
write.csv(selection, file.path(output_dir, "k_selection.csv"), row.names = FALSE)

plot_object <- ggplot2::ggplot(scores, ggplot2::aes(k, separation_cost)) +
  ggplot2::geom_line(color = "steelblue", linewidth = 0.9) +
  ggplot2::geom_point(color = "steelblue", size = 1.8) +
  ggplot2::geom_point(
    data = scores[scores$is_local_minimum, , drop = FALSE],
    color = "#F28E2B", size = 3
  ) +
  ggplot2::geom_point(
    data = scores[scores$selected, , drop = FALSE],
    color = "#D62728", size = 3.5
  ) +
  ggplot2::annotate(
    "text", x = selected_k, y = scores$separation_cost[selected_row],
    label = paste0("Suggested K = ", selected_k), color = "#D62728",
    vjust = -0.8, size = 3.6
  ) +
  ggplot2::scale_x_continuous(breaks = candidate_k) +
  ggplot2::labs(
    title = paste(cohort, "cluster-number selection"),
    subtitle = if (is.na(reference_k)) {
      "Complete-data IMGF final second-affs graph; no reliable reference K"
    } else {
      paste0("Complete-data IMGF graph; reference K = ", reference_k,
             " guides the choice among local minima")
    },
    x = "Number of clusters (K)", y = "Separation cost"
  ) +
  ggplot2::theme_classic(base_size = 11)

if (!is.na(reference_k)) {
  plot_object <- plot_object +
    ggplot2::geom_vline(
      xintercept = reference_k, linetype = "dashed", color = "#59A14F", linewidth = 0.7
    )
}

ggplot2::ggsave(
  file.path(output_dir, "k_selection_curve.pdf"), plot_object,
  device = grDevices::pdf, width = 7.2, height = 5.2, bg = "white"
)

cat(sprintf(
  "[%s] suggested K = %d; score-only K = %d; reference K = %s; local minima = %s\n",
  cohort, selected_k, scores$k[score_only_row],
  if (is.na(reference_k)) "NA" else as.character(reference_k),
  if (length(local_rows)) paste(scores$k[local_rows], collapse = ",") else "none"
))
