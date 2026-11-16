args <- commandArgs(trailingOnly = TRUE)


if (file.exists(file.path("src", "es_num_graph.R")) &&
    dir.exists("BRCA") && dir.exists("CRC")) {
  project_root <- "."
} else {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) != 1L) {
    stop("Unable to determine this script's location.")
  }
  script_path <- normalizePath(sub("^--file=", "", file_arg), winslash = "/")
  project_root <- dirname(dirname(script_path))
}
source(file.path(project_root, "src", "es_num_graph.R"))


argument_value <- function(name, default) {
  position <- match(name, args)
  if (is.na(position)) {
    return(default)
  }
  if (position == length(args)) {
    stop(paste("Missing value after", name))
  }
  args[position + 1L]
}


cohort_argument <- toupper(argument_value("--cohort", "ALL"))
if (!cohort_argument %in% c("ALL", "BRCA", "CRC")) {
  stop("--cohort must be all, BRCA, or CRC.")
}
k_min <- as.integer(argument_value("--k-min", "2"))
k_max <- as.integer(argument_value("--k-max", "10"))
if (is.na(k_min) || is.na(k_max) || k_min < 2L || k_max <= k_min) {
  stop("Use integer limits satisfying 2 <= --k-min < --k-max.")
}
candidate_k <- seq.int(k_min, k_max)
cohorts <- if (cohort_argument == "ALL") c("BRCA", "CRC") else cohort_argument

if (!requireNamespace("ggplot2", quietly = TRUE)) {
  stop("The R package ggplot2 is required to create the cluster-number plot.")
}


read_affinity <- function(path) {
  connection <- gzfile(path, open = "rt")
  on.exit(close(connection))
  graph <- read.csv(
    connection,
    row.names = 1,
    check.names = FALSE,
    stringsAsFactors = FALSE
  )
  W <- as.matrix(graph)
  storage.mode(W) <- "double"

  if (nrow(W) != ncol(W)) {
    stop(paste("Affinity graph is not square:", path))
  }
  if (is.null(rownames(W)) || is.null(colnames(W))) {
    stop(paste("Affinity graph does not contain patient IDs:", path))
  }
  if (!setequal(rownames(W), colnames(W))) {
    stop(paste("Row and column patient IDs do not match:", path))
  }
  W <- W[rownames(W), rownames(W), drop = FALSE]
  if (any(!is.finite(W))) {
    stop(paste("Affinity graph contains non-finite values:", path))
  }
  return(W)
}


estimate_one_cohort <- function(cohort) {
  cohort_root <- file.path(project_root, cohort)
  graph_path <- file.path(cohort_root, "results", "imgf", "union_graph.csv.gz")
  if (!file.exists(graph_path)) {
    stop(paste("Final second-affs graph was not found:", graph_path))
  }

  result_dir <- file.path(
    cohort_root, "results", "cluster_number_selection"
  )
  figure_dir <- file.path(cohort_root, "figures")
  dir.create(result_dir, recursive = TRUE, showWarnings = FALSE)
  dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)

  message(sprintf("[%s] Reading final second-affs graph", cohort))
  W <- read_affinity(graph_path)
  if (max(candidate_k) >= nrow(W)) {
    stop(sprintf(
      "[%s] The largest candidate K must be smaller than the number of patients.",
      cohort
    ))
  }

  message(sprintf(
    "[%s] Estimating K from %d candidates (%d-%d)",
    cohort, length(candidate_k), min(candidate_k), max(candidate_k)
  ))
  estimate <- es.num.graph(W, candidate_k)
  scores <- data.frame(k = candidate_k, value = estimate$value)
  scores$rank <- rank(scores$value, ties.method = "first")
  scores$recommendation <- ""
  scores$recommendation[scores$k == estimate$first] <- "best"
  scores$recommendation[scores$k == estimate$second] <- "second"

  scores_path <- file.path(result_dir, "cluster_number_scores.csv")
  summary_path <- file.path(result_dir, "cluster_number_estimate.csv")
  text_path <- file.path(result_dir, "cluster_number_summary.txt")
  figure_path <- file.path(
    figure_dir,
    sprintf(
      "cluster_number_selection_k%d_%d.png",
      min(candidate_k), max(candidate_k)
    )
  )

  write.csv(scores, scores_path, row.names = FALSE)
  source_graph_label <- gsub("\\\\", "/", graph_path)
  summary_table <- data.frame(
    cohort = cohort,
    source_graph = source_graph_label,
    score_representation = "discrete_one_hot_spectral_assignments",
    patients = nrow(W),
    candidate_k_min = min(candidate_k),
    candidate_k_max = max(candidate_k),
    best_k = estimate$first,
    second_k = estimate$second,
    best_value = scores$value[scores$k == estimate$first],
    second_value = scores$value[scores$k == estimate$second]
  )
  write.csv(summary_table, summary_path, row.names = FALSE)
  writeLines(c(
    paste("Cohort:", cohort),
    paste("Source graph:", source_graph_label),
    "Score representation: discrete one-hot spectral assignments",
    paste("Patients:", nrow(W)),
    paste("Candidate cluster counts:", paste(range(candidate_k), collapse = "-")),
    paste("Best cluster count:", estimate$first),
    paste("Second-best cluster count:", estimate$second),
    "Selection rule: the candidate with the smallest quality cost."
  ), text_path)

  plot_object <- ggplot2::ggplot(scores, ggplot2::aes(x = k, y = value)) +
    ggplot2::geom_line(color = "steelblue", linewidth = 1) +
    ggplot2::geom_point(color = "steelblue", size = 2) +
    ggplot2::geom_point(
      data = scores[scores$k == estimate$first, , drop = FALSE],
      color = "red",
      size = 3
    ) +
    ggplot2::annotate(
      "text",
      x = estimate$first,
      y = scores$value[scores$k == estimate$first],
      label = paste0("Best K = ", estimate$first),
      color = "red",
      vjust = -0.8,
      size = 3.5
    ) +
    ggplot2::scale_x_continuous(breaks = candidate_k) +
    ggplot2::labs(
      title = paste(cohort, "cluster-number estimation"),
      subtitle = "Final second-affs patient similarity graph",
      x = "Number of Clusters",
      y = "Separation Cost"
    ) +
    ggplot2::theme_classic(base_size = 11)
  ggplot2::ggsave(
    filename = figure_path,
    plot = plot_object,
    device = grDevices::png,
    width = 7,
    height = 5,
    dpi = 300,
    bg = "white"
  )
  ggplot2::ggsave(
    filename = sub("\\.png$", ".pdf", figure_path, ignore.case = TRUE),
    plot = plot_object,
    device = grDevices::pdf,
    width = 7,
    height = 5,
    bg = "white"
  )

  message(sprintf(
    "[%s] Best K = %d; second-best K = %d",
    cohort, estimate$first, estimate$second
  ))
  message(sprintf("[%s] Results saved to %s", cohort, result_dir))
  invisible(summary_table)
}


for (cohort in cohorts) {
  estimate_one_cohort(cohort)
}
