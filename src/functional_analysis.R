args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 7) {
  stop(paste(
    "Usage: functional_analysis.R <expression.tsv> <predictions.csv>",
    "<genesets.gmt> <results_dir> <seed> <threads> <cohort>"
  ))
}

expression_path <- args[[1]]
predictions_path <- args[[2]]
genesets_path <- args[[3]]
results_dir <- args[[4]]
seed <- as.integer(args[[5]])
threads <- as.integer(args[[6]])
cohort <- toupper(args[[7]])
if (!cohort %in% c("BRCA", "CRC")) {
  stop("Cohort must be BRCA or CRC")
}

required_packages <- c("limma", "fgsea")
missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_packages) > 0) {
  stop(paste("Missing R packages:", paste(missing_packages, collapse = ", ")))
}

dir.create(results_dir, recursive = TRUE, showWarnings = FALSE)
set.seed(seed)

expression <- read.delim(
  expression_path,
  row.names = 1,
  check.names = FALSE,
  stringsAsFactors = FALSE
)
predictions <- read.csv(predictions_path, stringsAsFactors = FALSE)
if (!all(c("sample_id", "cluster") %in% colnames(predictions))) {
  stop("Predictions must contain sample_id and cluster columns")
}
if (anyDuplicated(predictions$sample_id)) {
  stop("Predictions contain duplicate sample IDs")
}

shared_ids <- intersect(as.character(predictions$sample_id), rownames(expression))
if (length(shared_ids) < 3) {
  stop("Too few expression samples match the IMGF predictions")
}
predictions <- predictions[match(shared_ids, predictions$sample_id), , drop = FALSE]
expression <- expression[shared_ids, , drop = FALSE]
expression_matrix <- t(as.matrix(expression))
storage.mode(expression_matrix) <- "double"
if (any(!is.finite(expression_matrix))) {
  stop("Expression matrix contains nonfinite values")
}

gene_symbols <- vapply(
  colnames(expression),
  function(value) strsplit(value, "|", fixed = TRUE)[[1]][1],
  character(1)
)
gene_symbols[gene_symbols == ""] <- colnames(expression)[gene_symbols == ""]
rownames(expression_matrix) <- gene_symbols
expression_matrix <- expression_matrix[!duplicated(rownames(expression_matrix)), , drop = FALSE]

gmt_lines <- readLines(genesets_path, warn = FALSE)
gmt_parts <- strsplit(gmt_lines, "\t", fixed = TRUE)
gene_sets <- lapply(gmt_parts, function(parts) unique(parts[-1]))
names(gene_sets) <- vapply(gmt_parts, `[[`, character(1), 1)
gene_sets <- gene_sets[lengths(gene_sets) > 0]
if (length(gene_sets) == 0) {
  stop("No gene sets were read from the GMT file")
}

clusters <- sort(unique(predictions$cluster))
if (length(clusters) < 2) {
  stop("Functional analysis requires at least two IMGF clusters")
}
cluster_names <- paste0("Cluster", clusters)
score_matrix <- matrix(
  NA_real_,
  nrow = length(gene_sets),
  ncol = length(clusters),
  dimnames = list(names(gene_sets), cluster_names)
)
all_results <- list()

for (position in seq_along(clusters)) {
  cluster_id <- clusters[[position]]
  group <- factor(
    ifelse(predictions$cluster == cluster_id, "target", "other"),
    levels = c("other", "target")
  )
  if (sum(group == "target") < 2 || sum(group == "other") < 2) {
    stop(paste("Cluster", cluster_id, "does not contain enough samples"))
  }
  design <- model.matrix(~ group)
  fit <- limma::eBayes(limma::lmFit(expression_matrix, design))
  differential <- limma::topTable(
    fit,
    coef = 2,
    number = Inf,
    adjust.method = "BH",
    sort.by = "none"
  )
  ranks <- differential$logFC
  names(ranks) <- rownames(differential)
  ranks <- ranks[is.finite(ranks)]
  ranks <- sort(ranks[!duplicated(names(ranks))], decreasing = TRUE)
  enrichment <- suppressWarnings(fgsea::fgseaMultilevel(
    pathways = gene_sets,
    stats = ranks,
    minSize = 1,
    maxSize = Inf,
    nproc = threads
  ))
  enrichment <- as.data.frame(enrichment)
  enrichment$cluster <- cluster_id
  if ("leadingEdge" %in% colnames(enrichment)) {
    enrichment$leadingEdge <- vapply(
      enrichment$leadingEdge, paste, character(1), collapse = ";"
    )
  }
  all_results[[position]] <- enrichment
  valid <- is.finite(enrichment$pval) & is.finite(enrichment$NES)
  transformed <- -log10(enrichment$pval[valid] + 1e-5) * sign(enrichment$NES[valid])
  score_matrix[enrichment$pathway[valid], position] <- transformed
}

score_matrix[score_matrix < -2] <- -2
score_matrix[score_matrix > 2] <- 2
write.csv(score_matrix, file.path(results_dir, "functional_heatmap_matrix.csv"))
write.csv(
  do.call(rbind, all_results),
  file.path(results_dir, "fgsea_results.csv"),
  row.names = FALSE
)
