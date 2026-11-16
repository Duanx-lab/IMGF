args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("Usage: prepare_survival_comparison_rdata.R <input.RData> <output_dir> <top_features>")
}

input_path <- normalizePath(args[[1]], winslash = "/", mustWork = TRUE)
output_dir <- args[[2]]
top_features <- as.integer(args[[3]])
if (!is.finite(top_features) || top_features < 1) stop("top_features must be positive")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

loaded_env <- new.env(parent = emptyenv())
loaded <- load(input_path, envir = loaded_env)
required <- c("mydatGE", "mydatME", "mydatMI", "survival")
missing <- setdiff(required, loaded)
if (length(missing)) stop(paste("Missing RData objects:", paste(missing, collapse = ", ")))

matrices <- list(
  mRNA = loaded_env$mydatGE,
  Methylation = loaded_env$mydatME,
  miRNA = loaded_env$mydatMI
)
if (!all(vapply(matrices, is.matrix, logical(1)))) {
  stop("mydatGE, mydatME, and mydatMI must be matrices")
}
row_counts <- vapply(matrices, nrow, integer(1))
if (length(unique(row_counts)) != 1) stop("Omics matrices have different sample counts")

sample_ids <- rownames(matrices[[1]])
cohort <- tools::file_path_sans_ext(basename(input_path))
invalid_ids <- is.null(sample_ids) || length(sample_ids) != row_counts[[1]] ||
  any(is.na(sample_ids) | sample_ids == "") || anyDuplicated(sample_ids)
if (invalid_ids) sample_ids <- sprintf("%s_%04d", cohort, seq_len(row_counts[[1]]))
sample_ids <- as.character(sample_ids)

for (name in names(matrices)) {
  matrix_value <- matrices[[name]]
  if (!is.numeric(matrix_value)) storage.mode(matrix_value) <- "double"
  matrix_ids <- rownames(matrix_value)
  if (!is.null(matrix_ids) && !invalid_ids && !identical(as.character(matrix_ids), sample_ids)) {
    stop(paste("Sample row order differs in", name))
  }
  rownames(matrix_value) <- sample_ids
  if (is.null(colnames(matrix_value))) {
    colnames(matrix_value) <- sprintf("%s_feature_%06d", name, seq_len(ncol(matrix_value)))
  }
  colnames(matrix_value) <- make.unique(as.character(colnames(matrix_value)))
  matrices[[name]] <- matrix_value
}

column_variances <- function(matrix_value, block_size = 2000L) {
  result <- rep(NA_real_, ncol(matrix_value))
  starts <- seq.int(1L, ncol(matrix_value), by = block_size)
  for (start in starts) {
    indices <- start:min(start + block_size - 1L, ncol(matrix_value))
    block <- matrix_value[, indices, drop = FALSE]
    counts <- colSums(!is.na(block))
    means <- colMeans(block, na.rm = TRUE)
    centered <- sweep(block, 2L, means, FUN = "-")
    sums <- colSums(centered * centered, na.rm = TRUE)
    values <- sums / pmax(counts - 1L, 1L)
    values[counts < 2L] <- NA_real_
    result[indices] <- values
  }
  result
}

selected_rows <- list()
for (name in names(matrices)) {
  matrix_value <- matrices[[name]]
  variances <- column_variances(matrix_value)
  valid <- which(is.finite(variances) & variances > 0)
  if (!length(valid)) stop(paste("No variable features in", name))
  ordering <- order(-variances[valid], colnames(matrix_value)[valid], method = "radix")
  selected <- valid[ordering[seq_len(min(top_features, length(ordering)))]]
  selected_matrix <- matrix_value[, selected, drop = FALSE]
  if (any(!is.finite(selected_matrix))) stop(paste("Nonfinite selected values in", name))

  connection <- gzfile(file.path(output_dir, paste0(name, ".tsv.gz")), open = "wt")
  write.table(
    selected_matrix, connection, sep = "\t", quote = FALSE,
    row.names = TRUE, col.names = NA
  )
  close(connection)
  selected_rows[[name]] <- data.frame(
    modality = name,
    feature = colnames(matrix_value)[selected],
    variance = variances[selected],
    stringsAsFactors = FALSE
  )
}
write.csv(do.call(rbind, selected_rows), file.path(output_dir, "selected_features.csv"), row.names = FALSE)

normalize_name <- function(value) tolower(gsub("[^a-zA-Z0-9]", "", value))
resolve_column <- function(frame, exact_names, suffix_patterns, field) {
  normalized <- normalize_name(colnames(frame))
  exact <- match(normalize_name(exact_names), normalized, nomatch = 0L)
  exact <- exact[exact > 0L]
  if (length(exact)) return(colnames(frame)[exact[[1]]])
  for (pattern in suffix_patterns) {
    hits <- grep(pattern, normalized, perl = TRUE)
    if (length(hits) == 1L) return(colnames(frame)[hits])
  }
  stop(paste("Could not identify", field, "column. Available:", paste(colnames(frame), collapse = ", ")))
}

survival_frame <- as.data.frame(loaded_env$survival, stringsAsFactors = FALSE, check.names = FALSE)
if (nrow(survival_frame) != length(sample_ids)) {
  stop("Survival table row count differs from omics matrices")
}
time_column <- resolve_column(
  survival_frame,
  c("futime", "Survival", "time", "os.delay", "os_time", "overall_survival"),
  c("futime$", "survival$", "ostime$", "osdelay$", "time$"),
  "survival time"
)
event_column <- resolve_column(
  survival_frame,
  c("fustat", "Death", "status", "event", "os.event", "vital_status"),
  c("fustat$", "death$", "osevent$", "vitalstatus$", "status$", "event$"),
  "survival event"
)

time_values <- suppressWarnings(as.numeric(as.character(survival_frame[[time_column]])))
raw_event <- trimws(tolower(as.character(survival_frame[[event_column]])))
event_values <- suppressWarnings(as.numeric(raw_event))
event_values[raw_event %in% c("dead", "deceased", "death", "event", "yes", "true")] <- 1
event_values[raw_event %in% c("alive", "living", "censored", "no", "false")] <- 0
event_values[!event_values %in% c(0, 1)] <- NA_real_

survival_output <- data.frame(
  sample_id = sample_ids,
  time = time_values,
  event = event_values,
  stringsAsFactors = FALSE
)
write.csv(survival_output, file.path(output_dir, "survival.csv"), row.names = FALSE)

reference_column <- NA_character_
reference_values <- rep(NA_character_, nrow(survival_frame))
reference_candidates <- c("cms", "subtype", "class", "cluster", "label", "pam50")
normalized_columns <- normalize_name(colnames(survival_frame))
for (candidate in reference_candidates) {
  hits <- which(grepl(candidate, normalized_columns, fixed = TRUE))
  if (length(hits) != 1L) next
  raw_values <- trimws(as.character(survival_frame[[hits]]))
  cleaned <- raw_values
  cleaned[toupper(cleaned) %in% c("", "NA", "N/A", "NOLBL", "UNKNOWN", "UNCLASSIFIED")] <- NA_character_
  classes <- sort(unique(cleaned[!is.na(cleaned)]))
  numeric_cleaned <- suppressWarnings(as.numeric(cleaned))
  comparable <- !is.na(numeric_cleaned) & !is.na(event_values)
  same_as_event <-
    sum(comparable) == sum(!is.na(cleaned)) &&
    sum(comparable) == sum(!is.na(event_values)) &&
    all(numeric_cleaned[comparable] == event_values[comparable])
  if (length(classes) >= 2L && length(classes) <= 15L && !same_as_event) {
    reference_column <- colnames(survival_frame)[hits]
    reference_values <- cleaned
    break
  }
}
reference_class_count <- length(unique(reference_values[!is.na(reference_values)]))
write.csv(
  data.frame(
    sample_id = sample_ids,
    reference_label = reference_values,
    stringsAsFactors = FALSE
  ),
  file.path(output_dir, "reference_labels.csv"),
  row.names = FALSE
)
write.csv(
  data.frame(
    source = input_path,
    samples = length(sample_ids),
    time_column = time_column,
    event_column = event_column,
    valid_survival = sum(is.finite(time_values) & time_values >= 0 & event_values %in% c(0, 1)),
    events = sum(event_values == 1, na.rm = TRUE),
    reference_column = reference_column,
    reference_class_count = reference_class_count,
    top_features = top_features,
    stringsAsFactors = FALSE
  ),
  file.path(output_dir, "preparation_metadata.csv"),
  row.names = FALSE
)

cat("Prepared", cohort, "with", length(sample_ids), "samples\n")
