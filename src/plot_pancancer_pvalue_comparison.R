args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop(paste(
    "Usage: plot_pancancer_pvalue_comparison.R",
    "<method_comparison_logrank_pvalues.csv> <output_prefix>"
  ))
}

input_path <- args[[1]]
output_prefix <- args[[2]]

if (!requireNamespace("ggplot2", quietly = TRUE)) {
  stop("R package 'ggplot2' is required")
}
if (!requireNamespace("tidyr", quietly = TRUE)) {
  stop("R package 'tidyr' is required")
}

raw <- read.csv(input_path, check.names = FALSE, stringsAsFactors = FALSE)
required <- c(
  "cohort", "selected_k", "method",
  "p_overlap_0.4", "p_overlap_0.6", "p_overlap_0.8"
)
missing_columns <- setdiff(required, colnames(raw))
if (length(missing_columns)) {
  stop(paste("Input is missing columns:", paste(missing_columns, collapse = ", ")))
}
if (nrow(raw) != 40L) {
  stop(sprintf("Expected 40 cohort-method rows, found %d", nrow(raw)))
}

method_levels <- c("IMGF", "IntegrAO", "MSNE", "NEMO")
expected_cohort_levels <- c(
  "ACC", "BRCA1", "CRC", "GBM", "GBMLGG",
  "HNSC", "KICH", "LAML", "MESO", "UVM"
)
excluded_cohorts <- c("KICH", "LAML", "MESO", "UVM")
cohort_levels <- setdiff(expected_cohort_levels, excluded_cohorts)
if (!setequal(unique(raw$method), method_levels)) {
  stop("Method names do not match IMGF, IntegrAO, MSNE and NEMO")
}
if (!setequal(unique(raw$cohort), expected_cohort_levels)) {
  stop("Cohort names do not match the expected ten-data analysis")
}
if (anyDuplicated(raw[c("cohort", "method")])) {
  stop("Input contains duplicate cohort-method combinations")
}

k_per_cohort <- tapply(raw$selected_k, raw$cohort, function(x) length(unique(x)))
if (any(k_per_cohort != 1L)) {
  stop("A cohort has inconsistent selected K values across methods")
}

plot_raw <- raw[raw$cohort %in% cohort_levels, , drop = FALSE]
long <- tidyr::pivot_longer(
  plot_raw,
  cols = c("p_overlap_0.4", "p_overlap_0.6", "p_overlap_0.8"),
  names_to = "overlap_column",
  values_to = "p_value"
)
long$overlap_ratio <- sub("p_overlap_", "", long$overlap_column, fixed = TRUE)
long$p_value <- as.numeric(long$p_value)
if (any(!is.finite(long$p_value)) || any(long$p_value <= 0 | long$p_value > 1)) {
  stop("Every P value must be finite and in the interval (0, 1]")
}
expected_plot_values <- length(cohort_levels) * length(method_levels) * 3L
if (nrow(long) != expected_plot_values) {
  stop(sprintf("Expected %d plotted P values, found %d", expected_plot_values, nrow(long)))
}

long$minus_log10_p <- -log10(long$p_value)
long$method <- factor(long$method, levels = method_levels)
long$cohort <- factor(long$cohort, levels = cohort_levels)
long$overlap_ratio <- factor(long$overlap_ratio, levels = c("0.4", "0.6", "0.8"))
cohort_k <- setNames(raw$selected_k[match(cohort_levels, raw$cohort)], cohort_levels)
cohort_labels <- setNames(
  sprintf("%s\nK=%d", cohort_levels, cohort_k[cohort_levels]),
  cohort_levels
)

method_colors <- c(
  "IMGF" = "#3B73B9",
  "IntegrAO" = "#E6863B",
  "MSNE" = "#4FA3A5",
  "NEMO" = "#8A7AAE"
)
y_upper <- ceiling(max(long$minus_log10_p) + 0.8)
y_breaks <- pretty(c(0, y_upper), n = 6)
y_breaks <- y_breaks[y_breaks >= 0 & y_breaks <= y_upper]
p_reference <- -log10(0.05)
y_breaks <- sort(unique(c(y_breaks,p_reference)))
score_axis_labels <- function(values) vapply(values,function(value) {
  if(abs(value-p_reference)<1e-8) 'P=0.05' else format(value,trim=TRUE,scientific=FALSE)
},character(1))

plot_object <- ggplot2::ggplot(
  long,
  ggplot2::aes(x = cohort, y = minus_log10_p, fill = method)
) +
  ggplot2::geom_col(
    position = ggplot2::position_dodge2(width = 0.82, preserve = "single"),
    width = 0.78
  ) +
  ggplot2::geom_hline(
    yintercept = -log10(0.05), colour = '#d62728',
    linetype = 'dashed', linewidth = 0.45
  ) +
  ggplot2::facet_wrap(
    ~ overlap_ratio, ncol = 1,
    labeller = ggplot2::labeller(
      overlap_ratio = function(x) paste0("Overlap ratio = ", x)
    )
  ) +
  ggplot2::scale_fill_manual(values = method_colors, drop = FALSE) +
  ggplot2::scale_x_discrete(labels = cohort_labels, drop = FALSE) +
  ggplot2::scale_y_continuous(
    limits = c(0, y_upper), breaks = y_breaks, labels = score_axis_labels,
    expand = ggplot2::expansion(mult = c(0, 0.015))
  ) +
  ggplot2::labs(
    x = NULL,
    y = expression(-log[10](italic(P))),
    fill = "Method",
    caption = NULL
  ) +
  ggplot2::theme_classic(base_size = 9, base_family = "Arial") +
  ggplot2::theme(
    axis.line.x = ggplot2::element_line(linewidth = 0.4, colour = "black"),
    axis.line.y = ggplot2::element_line(linewidth = 0.4, colour = "black"),
    axis.ticks = ggplot2::element_line(linewidth = 0.35, colour = "black"),
    axis.text.x = ggplot2::element_text(
      angle = 42, hjust = 1, vjust = 1, size = 7.5, colour = "black"
    ),
    axis.text.y = ggplot2::element_text(size = 7.5, colour = "black"),
    axis.title.y = ggplot2::element_text(size = 10, margin = ggplot2::margin(r = 7)),
    panel.grid.major.y = ggplot2::element_line(colour = "#D9D9D9", linewidth = 0.3),
    panel.grid.minor = ggplot2::element_blank(),
    strip.background = ggplot2::element_blank(),
    strip.text = ggplot2::element_blank(),
    panel.spacing = grid::unit(10, "pt"),
    legend.position = "bottom",
    legend.direction = "horizontal",
    legend.title = ggplot2::element_text(size = 8.5, face = "bold"),
    legend.text = ggplot2::element_text(size = 8),
    legend.key.width = grid::unit(16, "pt"),
    plot.caption = ggplot2::element_text(size = 6.5, colour = "#4D4D4D", hjust = 0),
    plot.margin = ggplot2::margin(8, 10, 8, 10)
  ) +
  ggplot2::guides(
    fill = ggplot2::guide_legend(nrow = 1, byrow = TRUE)
  )

output_dir <- dirname(output_prefix)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
pdf_path <- paste0(output_prefix, ".pdf")
png_path <- paste0(output_prefix, ".png")
svg_path <- paste0(output_prefix, ".svg")
tiff_path <- paste0(output_prefix, ".tiff")

width_mm <- 183
height_mm <- 205
width_in <- width_mm / 25.4
height_in <- height_mm / 25.4
if (requireNamespace("svglite", quietly = TRUE)) {
  svglite::svglite(svg_path, width = width_in, height = height_in)
} else {
  grDevices::svg(
    svg_path, width = width_in, height = height_in,
    family = "Arial", onefile = TRUE
  )
}
print(plot_object)
grDevices::dev.off()

grDevices::cairo_pdf(
  pdf_path, width = width_in, height = height_in,
  family = "Arial", onefile = TRUE
)
print(plot_object)
grDevices::dev.off()

grDevices::png(
  png_path, width = width_in, height = height_in,
  units = "in", res = 300, type = "cairo-png", bg = "white"
)
print(plot_object)
grDevices::dev.off()

grDevices::tiff(
  tiff_path, width = width_in, height = height_in,
  units = "in", res = 600, compression = "lzw",
  type = "cairo", bg = "white"
)
print(plot_object)
grDevices::dev.off()

cat(sprintf("Plotted %d P values from %d cohort-method rows.\n", nrow(long), nrow(plot_raw)))
cat(sprintf("SVG: %s\n", svg_path))
cat(sprintf("PDF: %s\n", pdf_path))
cat(sprintf("PNG: %s\n", png_path))
cat(sprintf("TIFF: %s\n", tiff_path))
