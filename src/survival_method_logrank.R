args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5) {
  stop("Usage: survival_method_logrank.R <survival.csv> <curve.pdf> <summary.csv> <counts.csv> <title>")
}

input_path <- args[[1]]
pdf_path <- args[[2]]
summary_path <- args[[3]]
counts_path <- args[[4]]
plot_title <- args[[5]]

if (!requireNamespace("survival", quietly = TRUE)) stop("R package survival is required")
data <- read.csv(input_path, stringsAsFactors = FALSE, check.names = FALSE)
required <- c("sample_id", "time", "event", "cluster")
if (!all(required %in% colnames(data))) stop("Survival input lacks required columns")

valid <- is.finite(data$time) & data$time >= 0 & data$event %in% c(0, 1) & !is.na(data$cluster)
data <- data[valid, required, drop = FALSE]
data$cluster <- factor(data$cluster, levels = sort(unique(data$cluster)))
if (nlevels(droplevels(data$cluster)) < 2L) stop("Fewer than two clusters have valid survival data")

formula <- survival::Surv(time, event) ~ cluster
fit <- survival::survfit(formula, data = data)
test <- survival::survdiff(formula, data = data)
degrees <- length(test$n) - 1L
p_value <- stats::pchisq(test$chisq, df = degrees, lower.tail = FALSE)

cluster_levels <- levels(data$cluster)
counts <- do.call(rbind, lapply(cluster_levels, function(level) {
  subset <- data[data$cluster == level, , drop = FALSE]
  data.frame(cluster = level, samples = nrow(subset), events = sum(subset$event == 1))
}))
write.csv(counts, counts_path, row.names = FALSE)
write.csv(
  data.frame(
    global_logrank_p = p_value,
    chisq = unname(test$chisq),
    df = degrees,
    valid_samples = nrow(data),
    events = sum(data$event == 1),
    populated_clusters = length(cluster_levels)
  ),
  summary_path,
  row.names = FALSE
)

dir.create(dirname(pdf_path), recursive = TRUE, showWarnings = FALSE)
palette <- c("#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#B07AA1", "#76B7B2")
colors <- palette[seq_len(length(cluster_levels))]
grDevices::pdf(pdf_path, width = 7.2, height = 5.8, onefile = TRUE)
graphics::par(mar = c(4.5, 4.6, 4.0, 1.0))
graphics::plot(
  fit, col = colors, lwd = 2, mark.time = TRUE,
  xlab = "Survival time (source units)", ylab = "Survival probability",
  main = plot_title, conf.int = FALSE
)
legend_labels <- sprintf(
  "Cluster %s (n=%d, events=%d)", counts$cluster, counts$samples, counts$events
)
graphics::legend("bottomleft", legend = legend_labels, col = colors, lwd = 2, bty = "n", cex = 0.82)
graphics::mtext(sprintf("Global log-rank p = %.4g", p_value), side = 3, line = 0.4, adj = 1, cex = 0.9)
grDevices::dev.off()

cat(sprintf("Global log-rank p = %.10g\n", p_value))
