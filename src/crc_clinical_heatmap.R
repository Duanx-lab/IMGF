args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 6) {
  stop(paste(
    "Usage: crc_clinical_heatmap.R <clinical.csv|RData> <predictions.csv>",
    "<output.pdf> <plot_data.csv> <clinical_object|auto>",
    "<alignment:auto|id|row-order>"
  ))
}

clinical_path <- args[[1]]
predictions_path <- args[[2]]
output_path <- args[[3]]
plot_data_path <- args[[4]]
clinical_object <- args[[5]]
alignment_method <- args[[6]]
if (!alignment_method %in% c("auto", "id", "row-order")) {
  stop("Alignment must be one of: auto, id, row-order")
}

required_packages <- c("ComplexHeatmap", "circlize", "grid")
missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_packages) > 0) {
  stop(paste("Missing R packages:", paste(missing_packages, collapse = ", ")))
}

normalize_name <- function(value) {
  tolower(gsub("[^a-zA-Z0-9]", "", value))
}

aliases <- list(
  sample_id = c("sample_id", "sample", "patient_id", "patient", "id"),
  Sex = c("Sex", "sex", "gender"),
  Age = c("Age", "age", "age_at_diagnosis"),
  TNM = c("tnm.stage", "tnm_stage", "TNM", "stage", "pathologic_stage"),
  MMR = c("mmr.status", "mmr_status", "MMR"),
  CIMP = c("cimp.status", "cimp_status", "CIMP"),
  BRAF = c("braf.mutation", "braf_mutation", "BRAF"),
  KRAS = c("kras.mutation", "kras_mutation", "KRAS")
)

resolve_column <- function(frame, candidates, required = TRUE) {
  normalized_columns <- normalize_name(colnames(frame))
  hits <- which(normalized_columns %in% normalize_name(candidates))
  if (length(hits) > 1) {
    stop(paste("Ambiguous clinical columns:", paste(colnames(frame)[hits], collapse = ", ")))
  }
  if (length(hits) == 0) {
    if (required) {
      stop(paste("Missing clinical field; accepted names:", paste(candidates, collapse = ", ")))
    }
    return(NA_character_)
  }
  colnames(frame)[hits]
}

clinical_score <- function(frame) {
  sum(vapply(
    aliases[names(aliases) != "sample_id"],
    function(candidate) {
      any(normalize_name(colnames(frame)) %in% normalize_name(candidate))
    },
    logical(1)
  ))
}

read_clinical <- function(path, object_name) {
  extension <- tolower(tools::file_ext(path))
  if (extension %in% c("csv", "txt", "tsv")) {
    separator <- if (extension %in% c("txt", "tsv")) "\t" else ","
    return(read.table(
      path, header = TRUE, sep = separator, check.names = FALSE,
      stringsAsFactors = FALSE, quote = "\"", comment.char = ""
    ))
  }
  if (extension %in% c("rdata", "rda")) {
    environment <- new.env(parent = emptyenv())
    loaded <- load(path, envir = environment)
    frames <- loaded[vapply(loaded, function(name) {
      is.data.frame(environment[[name]]) || is.matrix(environment[[name]])
    }, logical(1))]
    if (object_name != "auto") {
      if (!object_name %in% loaded) {
        stop(paste("Clinical object is absent from RData:", object_name))
      }
      return(as.data.frame(environment[[object_name]], check.names = FALSE))
    }
    if (length(frames) == 0) {
      stop("The RData file contains no data frame or matrix")
    }
    scores <- vapply(frames, function(name) clinical_score(environment[[name]]), numeric(1))
    best <- frames[scores == max(scores)]
    if (length(best) != 1 || max(scores) < 7) {
      stop(paste(
        "Could not uniquely identify a clinical object with all seven fields; candidates:",
        paste(paste0(frames, "=", scores), collapse = ", ")
      ))
    }
    return(as.data.frame(environment[[best]], check.names = FALSE))
  }
  stop("Clinical input must be CSV, TSV, TXT, RData, or RDA")
}

binary_value <- function(values, positive, negative, field) {
  text <- tolower(trimws(as.character(values)))
  text <- gsub("[^a-z0-9]+", "", text)
  result <- rep(NA_real_, length(text))
  result[text %in% normalize_name(positive)] <- 1
  result[text %in% normalize_name(negative)] <- 0
  numeric_values <- suppressWarnings(as.numeric(as.character(values)))
  numeric_valid <- is.na(result) & numeric_values %in% c(0, 1)
  result[numeric_valid] <- numeric_values[numeric_valid]
  unknown <- unique(as.character(values)[is.na(result) & !is.na(values) & trimws(as.character(values)) != ""])
  if (length(unknown) > 0) {
    warning(paste(field, "contains unrecognized values set to NA:", paste(unknown, collapse = ", ")))
  }
  result
}

tnm_value <- function(values) {
  text <- toupper(trimws(as.character(values)))
  text <- sub("^STAGE[ _-]*", "", text)
  text <- sub("[ABC].*$", "", text)
  mapping <- c("I" = 1, "II" = 2, "III" = 3, "IV" = 4)
  result <- unname(mapping[text])
  numeric_values <- suppressWarnings(as.numeric(text))
  result[is.na(result) & numeric_values %in% 1:4] <- numeric_values[
    is.na(result) & numeric_values %in% 1:4
  ]
  as.numeric(result)
}

clinical <- read_clinical(clinical_path, clinical_object)
predictions <- read.csv(predictions_path, stringsAsFactors = FALSE, check.names = FALSE)
if (!all(c("sample_id", "cluster") %in% colnames(predictions))) {
  stop("Predictions must contain sample_id and cluster columns")
}
if (anyDuplicated(predictions$sample_id)) {
  stop("Predictions contain duplicate sample IDs")
}
if (!setequal(sort(unique(predictions$cluster)), 1:4)) {
  stop("Current CRC predictions must contain Clusters 1, 2, 3, and 4")
}

sample_column <- resolve_column(clinical, aliases$sample_id, required = FALSE)
if (alignment_method == "row-order") {
  if (nrow(clinical) != nrow(predictions)) {
    stop(paste(
      "Row-order alignment requires equal clinical and prediction row counts:",
      nrow(clinical), "versus", nrow(predictions)
    ))
  }
  clinical$sample_id <- as.character(predictions$sample_id)
  alignment_mode <- "explicit row-order mapping to current CRC proxy IDs"
} else if (is.na(sample_column)) {
  if (alignment_method == "id") {
    stop("ID alignment was requested, but the clinical table has no accepted sample-ID column")
  }
  if (nrow(clinical) != nrow(predictions)) {
    stop(paste(
      "Clinical data have no sample ID column and row count differs from predictions:",
      nrow(clinical), "versus", nrow(predictions)
    ))
  }
  clinical$sample_id <- as.character(predictions$sample_id)
  alignment_mode <- "automatic stable row-order mapping to current CRC proxy IDs"
} else {
  clinical$sample_id <- as.character(clinical[[sample_column]])
  alignment_mode <- paste("explicit clinical ID column", sample_column)
}
if (anyDuplicated(clinical$sample_id)) {
  stop("Clinical data contain duplicate sample IDs")
}

resolved <- vapply(
  aliases[names(aliases) != "sample_id"],
  function(candidate) resolve_column(clinical, candidate),
  character(1)
)
clinical_selected <- data.frame(
  sample_id = clinical$sample_id,
  clinical_present = TRUE,
  Sex = clinical[[resolved[["Sex"]]]],
  Age = clinical[[resolved[["Age"]]]],
  TNM = clinical[[resolved[["TNM"]]]],
  MMR = clinical[[resolved[["MMR"]]]],
  CIMP = clinical[[resolved[["CIMP"]]]],
  BRAF = clinical[[resolved[["BRAF"]]]],
  KRAS = clinical[[resolved[["KRAS"]]]],
  stringsAsFactors = FALSE
)

joined <- merge(
  predictions[, c("sample_id", "cluster")], clinical_selected,
  by = "sample_id", all.x = TRUE, sort = FALSE
)
joined <- joined[match(predictions$sample_id, joined$sample_id), ]
if (any(is.na(joined$cluster))) {
  stop("Failed to preserve the prediction order while joining clinical data")
}
missing_patients <- sum(is.na(joined$clinical_present))
if (missing_patients > 0) {
  stop(paste(missing_patients, "predicted patients are absent from clinical data"))
}
joined$clinical_present <- NULL

joined$Sex_num <- binary_value(joined$Sex, c("M", "Male"), c("F", "Female"), "Sex")
joined$Age_num <- suppressWarnings(as.numeric(as.character(joined$Age)))
joined$TNM_num <- tnm_value(joined$TNM)
joined$MMR_num <- binary_value(joined$MMR, c("MSI", "MSIH", "Deficient", "dMMR"),
                               c("MSS", "Proficient", "pMMR"), "MMR")
joined$CIMP_num <- binary_value(joined$CIMP, c("1", "Positive", "High", "CIMPH"),
                                c("0", "Negative", "Low", "CIMP0"), "CIMP")
joined$BRAF_num <- binary_value(joined$BRAF, c("1", "Mut", "Mutation", "Mutated"),
                                c("0", "WT", "Wildtype"), "BRAF")
joined$KRAS_num <- binary_value(joined$KRAS, c("1", "Mut", "Mutation", "Mutated"),
                                c("0", "WT", "Wildtype"), "KRAS")
joined <- joined[order(joined$cluster, joined$sample_id), ]
joined$Cluster <- factor(
  joined$cluster, levels = 1:4,
  labels = paste("Cluster", 1:4)
)

dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)
dir.create(dirname(plot_data_path), recursive = TRUE, showWarnings = FALSE)
write.csv(joined, plot_data_path, row.names = FALSE)

binary_matrix <- as.matrix(joined[, c("Sex_num", "MMR_num", "CIMP_num", "BRAF_num", "KRAS_num")])
colnames(binary_matrix) <- c("Sex", "MMR", "CIMP", "BRAF", "KRAS")
age_matrix <- matrix(joined$Age_num, ncol = 1, dimnames = list(NULL, "Age"))
tnm_matrix <- matrix(joined$TNM_num, ncol = 1, dimnames = list(NULL, "TNM"))

crc_colors <- c(
  "Cluster 1" = "#9467bd", "Cluster 2" = "#8c564b",
  "Cluster 3" = "#e377c2", "Cluster 4" = "#7f7f7f"
)
binary_colors <- c("0" = "#F1FAEE", "1" = "#1D3557")
binary_function <- circlize::colorRamp2(c(0, 1), unname(binary_colors))
age_limits <- stats::quantile(joined$Age_num, c(0.05, 0.50, 0.95), na.rm = TRUE)
if (any(!is.finite(age_limits)) || length(unique(age_limits)) < 3) {
  age_limits <- c(20, 60, 100)
}
age_function <- circlize::colorRamp2(age_limits, c("#FFF2CC", "#F8766D", "#B2182B"))
tnm_colors <- c("1" = "#D9F0F0", "2" = "#80CDC1", "3" = "#35978F", "4" = "#01665E")

row_annotation <- ComplexHeatmap::rowAnnotation(
  Cluster = joined$Cluster,
  col = list(Cluster = crc_colors),
  width = grid::unit(4, "mm"),
  show_annotation_name = FALSE
)

common_options <- list(
  cluster_rows = FALSE, cluster_columns = FALSE,
  show_row_names = FALSE, row_split = joined$Cluster,
  row_gap = grid::unit(1.8, "mm"), column_names_rot = 45,
  column_names_gp = grid::gpar(fontsize = 9),
  show_heatmap_legend = FALSE, border = TRUE,
  na_col = "#E6E6E6"
)
binary_heatmap <- do.call(
  ComplexHeatmap::Heatmap,
  c(list(binary_matrix, name = "Binary", col = binary_function), common_options)
)
age_heatmap <- do.call(
  ComplexHeatmap::Heatmap,
  c(list(age_matrix, name = "Age", col = age_function), common_options)
)
tnm_heatmap <- do.call(
  ComplexHeatmap::Heatmap,
  c(list(tnm_matrix, name = "TNM", col = tnm_colors), common_options)
)

legends <- list(
  ComplexHeatmap::Legend(
    title = "Sex / MMR / CIMP / Mutation", at = c(0, 1),
    labels = c("Female / MSS / Negative / WT", "Male / MSI / Positive / Mut"),
    legend_gp = grid::gpar(fill = binary_colors)
  ),
  ComplexHeatmap::Legend(title = "Age (years)", col_fun = age_function),
  ComplexHeatmap::Legend(
    title = "TNM stage", at = 1:4, labels = c("I", "II", "III", "IV"),
    legend_gp = grid::gpar(fill = tnm_colors)
  )
)

grDevices::pdf(output_path, width = 10.5, height = 10.5, onefile = TRUE)
ComplexHeatmap::draw(
  row_annotation + binary_heatmap + age_heatmap + tnm_heatmap,
  heatmap_legend_list = legends,
  heatmap_legend_side = "bottom",
  annotation_legend_side = "bottom",
  merge_legend = TRUE,
  column_title = NULL
)
grDevices::dev.off()

cat("CRC clinical heatmap saved:", output_path, "\n")
cat("Plot data saved:", plot_data_path, "\n")
