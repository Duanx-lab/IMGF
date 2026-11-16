args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop("Usage: survival_logrank_pvalue_only.R <survival.csv> <summary.csv>")
}

input_path <- args[[1]]
summary_path <- args[[2]]

if (!requireNamespace("survival", quietly = TRUE)) stop("R package survival is required")
data <- read.csv(input_path, stringsAsFactors = FALSE, check.names = FALSE)
required <- c("sample_id", "time", "event", "cluster")
if (!all(required %in% colnames(data))) stop("Survival input lacks required columns")

valid <- is.finite(data$time) & data$time >= 0 &
  data$event %in% c(0, 1) & !is.na(data$cluster)
data <- data[valid, required, drop = FALSE]
data$cluster <- factor(data$cluster, levels = sort(unique(data$cluster)))
if (nlevels(droplevels(data$cluster)) < 2L) {
  stop("Fewer than two clusters have valid survival data")
}

test <- survival::survdiff(survival::Surv(time, event) ~ cluster, data = data)
degrees <- length(test$n) - 1L
p_value <- stats::pchisq(test$chisq, df = degrees, lower.tail = FALSE)

dir.create(dirname(summary_path), recursive = TRUE, showWarnings = FALSE)
write.csv(
  data.frame(global_logrank_p = p_value),
  summary_path,
  row.names = FALSE
)
cat(sprintf("Global log-rank p = %.10g\n", p_value))
