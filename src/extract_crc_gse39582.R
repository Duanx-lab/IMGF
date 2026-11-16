args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4) {
  stop("Usage: extract_crc_gse39582.R RDATA GENES_CSV EXPRESSION_TSV_GZ CLINICAL_CSV")
}

rdata_path <- args[[1]]
genes_path <- args[[2]]
expression_path <- args[[3]]
clinical_path <- args[[4]]

objects <- new.env(parent = emptyenv())
load(rdata_path, envir = objects)
required <- c("GSE39582_ge.syms", "GSE39582_info", "GSE39582_CMS")
missing <- required[!vapply(required, exists, logical(1), envir = objects, inherits = FALSE)]
if (length(missing) > 0) {
  stop("GSE39582 RData lacks: ", paste(missing, collapse = ", "))
}

requested <- unique(as.character(read.csv(genes_path, stringsAsFactors = FALSE)$feature))
expression <- get("GSE39582_ge.syms", envir = objects)
common <- requested[requested %in% rownames(expression)]
if (length(common) == 0) {
  stop("No requested gene is present in GSE39582_ge.syms")
}

external <- t(expression[common, , drop = FALSE])
external_frame <- data.frame(
  sample_id = rownames(external), external,
  check.names = FALSE, stringsAsFactors = FALSE
)
connection <- gzfile(expression_path, open = "wt")
write.table(
  external_frame, connection, sep = "\t", quote = FALSE,
  row.names = FALSE, col.names = TRUE
)
close(connection)

clinical <- get("GSE39582_info", envir = objects)
cms <- get("GSE39582_CMS", envir = objects)
sample_ids <- rownames(clinical)
cms_values <- rep(NA_character_, length(sample_ids))
names(cms_values) <- sample_ids
cms_values[intersect(sample_ids, names(cms))] <- cms[intersect(sample_ids, names(cms))]
clinical_frame <- data.frame(
  sample_id = sample_ids,
  CMS = unname(cms_values[sample_ids]),
  os_time_month = as.numeric(clinical$os.delay),
  os_event = as.numeric(clinical$os.event),
  stringsAsFactors = FALSE
)
write.csv(clinical_frame, clinical_path, row.names = FALSE, quote = TRUE)

cat("Requested genes:", length(requested), "\n")
cat("Matched genes:", length(common), "\n")
cat("Expression samples:", nrow(external_frame), "\n")
cat("CMS-labelled samples:", sum(!is.na(clinical_frame$CMS)), "\n")
