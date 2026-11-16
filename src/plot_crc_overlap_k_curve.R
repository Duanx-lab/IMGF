args <- commandArgs(trailingOnly = TRUE)

argument_value <- function(name, default) {
  position <- match(name, args)
  if (is.na(position)) return(default)
  if (position == length(args)) stop(paste("Missing value after", name))
  args[[position + 1L]]
}

overlap <- as.numeric(argument_value("--overlap", "0.7"))
k_min <- as.integer(argument_value("--k-min", "2"))
k_max <- as.integer(argument_value("--k-max", "15"))
if (!is.finite(overlap) || overlap <= 0 || overlap > 1) {
  stop("--overlap must be in (0, 1].")
}
if (!is.finite(k_min) || !is.finite(k_max) || k_min < 2L || k_max <= k_min) {
  stop("Use integer limits satisfying 2 <= --k-min < --k-max.")
}

if (file.exists(file.path("src", "es_num_graph.R")) && dir.exists("CRC")) {
  project_root <- "."
} else {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) != 1L) stop("Unable to determine project root.")
  script_path <- normalizePath(sub("^--file=", "", file_arg), winslash = "/")
  project_root <- dirname(dirname(script_path))
}

if (!requireNamespace("ggplot2", quietly = TRUE)) {
  stop("The R package ggplot2 is required.")
}
if (!requireNamespace("jsonlite", quietly = TRUE)) {
  stop("The R package jsonlite is required for provenance validation.")
}
if (!requireNamespace("ragg", quietly = TRUE)) {
  stop("The R package ragg is required for the PNG preview.")
}

audit_path <- file.path(project_root, "CRC", "reports", "data_audit.json")
audit <- jsonlite::fromJSON(audit_path, simplifyVector = TRUE)
recorded_overlap <- as.numeric(audit$missingness$overlap_ratio)
if (!isTRUE(all.equal(recorded_overlap, overlap, tolerance = 1e-12))) {
  stop(sprintf(
    "Requested overlap %.3f does not match the saved CRC graph provenance %.3f.",
    overlap, recorded_overlap
  ))
}

source(file.path(project_root, "src", "es_num_graph.R"))
graph_path <- file.path(
  project_root, "CRC", "results", "imgf", "union_graph.csv.gz"
)
connection <- gzfile(graph_path, open = "rt")
on.exit(close(connection), add = TRUE)
graph <- read.csv(
  connection, row.names = 1, check.names = FALSE, stringsAsFactors = FALSE
)
close(connection)
on.exit(NULL, add = FALSE)
W <- as.matrix(graph)
storage.mode(W) <- "double"

if (nrow(W) != ncol(W)) stop("Final affinity graph is not square.")
if (is.null(rownames(W)) || is.null(colnames(W))) {
  stop("Final affinity graph does not contain patient IDs.")
}
if (!setequal(rownames(W), colnames(W))) {
  stop("Final affinity graph row and column patient IDs do not match.")
}
W <- W[rownames(W), rownames(W), drop = FALSE]
if (any(!is.finite(W))) stop("Final affinity graph contains nonfinite values.")

candidate_k <- seq.int(k_min, min(k_max, nrow(W) - 1L))
estimate <- es.num.graph(W, candidate_k)
scores <- data.frame(k = candidate_k, separation_cost = as.numeric(estimate$value))
scores$rank <- rank(scores$separation_cost, ties.method = "first")
scores$is_local_minimum <- FALSE
if (nrow(scores) >= 3L) {
  for (index in 2:(nrow(scores) - 1L)) {
    center <- scores$separation_cost[index]
    left <- scores$separation_cost[index - 1L]
    right <- scores$separation_cost[index + 1L]
    scores$is_local_minimum[index] <-
      center <= left && center <= right && (center < left || center < right)
  }
}
best_row <- which.min(scores$separation_cost)
best_k <- scores$k[best_row]

overlap_tag <- gsub("\\.", "_", sprintf("%.1f", overlap))
result_dir <- file.path(
  project_root, "CRC", "results",
  paste0("cluster_number_selection_overlap_", overlap_tag)
)
figure_stem <- file.path(
  project_root, "CRC", "figures",
  sprintf(
    "cluster_number_selection_overlap_%s_k%d_%d",
    overlap_tag, min(candidate_k), max(candidate_k)
  )
)
dir.create(result_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(dirname(figure_stem), recursive = TRUE, showWarnings = FALSE)

write.csv(scores, file.path(result_dir, "cluster_number_scores.csv"), row.names = FALSE)
summary <- data.frame(
  cohort = "CRC",
  overlap_ratio = overlap,
  source_graph = gsub("\\\\", "/", graph_path),
  patients = nrow(W),
  candidate_k_min = min(candidate_k),
  candidate_k_max = max(candidate_k),
  global_minimum_k = best_k,
  global_minimum_cost = scores$separation_cost[best_row],
  local_minima = paste(scores$k[scores$is_local_minimum], collapse = ";"),
  score_representation = "discrete_one_hot_spectral_assignments",
  stringsAsFactors = FALSE
)
write.csv(summary, file.path(result_dir, "cluster_number_estimate.csv"), row.names = FALSE)

plot_object <- ggplot2::ggplot(
  scores, ggplot2::aes(x = k, y = separation_cost)
) +
  ggplot2::geom_line(color = "#4C84B1", linewidth = 0.9) +
  ggplot2::geom_point(color = "#4C84B1", size = 2.1) +
  ggplot2::geom_point(
    data = scores[scores$is_local_minimum, , drop = FALSE],
    color = "#F28E2B", size = 3
  ) +
  ggplot2::geom_point(
    data = scores[best_row, , drop = FALSE],
    color = "#D62728", size = 3.5
  ) +
  ggplot2::annotate(
    "text", x = best_k, y = scores$separation_cost[best_row],
    label = paste0("Global minimum K = ", best_k),
    color = "#D62728", vjust = -0.9, size = 3.6
  ) +
  ggplot2::scale_x_continuous(breaks = candidate_k) +
  ggplot2::labs(
    title = "CRC cluster-number estimation",
    subtitle = sprintf(
      "Final second-affs patient similarity graph (overlap = %.1f)", overlap
    ),
    x = "Number of clusters (K)",
    y = "Separation cost"
  ) +
  ggplot2::theme_classic(base_size = 11, base_family = "sans") +
  ggplot2::theme(
    axis.line = ggplot2::element_line(linewidth = 0.4, colour = "black"),
    axis.ticks = ggplot2::element_line(linewidth = 0.4, colour = "black"),
    plot.title = ggplot2::element_text(face = "bold"),
    plot.margin = ggplot2::margin(8, 14, 8, 8)
  )

pdf_path <- paste0(figure_stem, ".pdf")
grDevices::cairo_pdf(pdf_path, width = 7.2, height = 5.2, family = "sans")
print(plot_object)
grDevices::dev.off()


png_path <- paste0(figure_stem, ".png")
png_temp <- tempfile(pattern = "crc_k_overlap_0_7_", fileext = ".png")
ragg::agg_png(
  png_temp, width = 7.2, height = 5.2, units = "in", res = 300,
  background = "white"
)
print(plot_object)
grDevices::dev.off()
if (!file.copy(png_temp, png_path, overwrite = TRUE)) {
  stop("Unable to copy the rendered PNG preview to the CRC figure directory.")
}
unlink(png_temp)

cat(sprintf(
  "CRC overlap %.1f K curve saved; global minimum K=%d; local minima=%s\n",
  overlap, best_k,
  if (any(scores$is_local_minimum)) {
    paste(scores$k[scores$is_local_minimum], collapse = ",")
  } else {
    "none"
  }
))
