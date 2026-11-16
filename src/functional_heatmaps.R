args <- commandArgs(trailingOnly = TRUE)
.libPaths(c("D:/integrAO/vs/tools/R/figure_pdf_library",.libPaths()))
if (length(args) != 8) {
  stop(paste(
    "Usage: functional_heatmaps.R <expression.tsv> <predictions.csv>",
    "<genesets.gmt> <results_dir> <figure.png> <seed> <threads> <cohort>"
  ))
}

expression_path <- args[[1]]
predictions_path <- args[[2]]
genesets_path <- args[[3]]
results_dir <- args[[4]]
figure_path <- args[[5]]
seed <- as.integer(args[[6]])
threads <- as.integer(args[[7]])
cohort <- toupper(args[[8]])
if (!cohort %in% c("BRCA", "CRC")) {
  stop("Cohort must be BRCA or CRC")
}

required_packages <- c("limma", "fgsea", "pheatmap", "cowplot", "ggplot2")
missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_packages) > 0) {
  stop(paste("Missing R packages:", paste(missing_packages, collapse = ", ")))
}

dir.create(results_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(dirname(figure_path), recursive = TRUE, showWarnings = FALSE)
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

pathway_groups <- list(
  Signatures = c(
    "Epithelial" = "EPITH_LOBODA",
    "WNT targets" = "WNT_FLIER",
    "MYC targets" = "MYC_TARGETS_ZELLER",
    "Mesenchymal" = "MESENCH_LOBODA",
    "EMT activation" = "EMT_CORE_GENES",
    "TGFB activation" = "TGFB_KEGG",
    "Matrix remodeling" = "MATRIX_REMODEL_REACTOME",
    "Wound response" = "WOUND_RESPONSE_GO_BP",
    "Cancer stem cell" = "CSC_BATLLE"
  ),
  Pathways = c(
    "MAPK" = "MAPK_KEGG",
    "PI3K" = "PI3K_ACT_REACTOME",
    "SRC" = "SRC_ACT_BILD",
    "JAK-STAT" = "JAK_STAT_KEGG",
    "Caspases" = "CASPASE_BIOCARTA",
    "Proteasome" = "PROTEASOME_KEGG",
    "Cell cycle" = "KEGG_CELL_CYCLE",
    "Translation ribosome" = "TRANSLATION_RIBOS_REACTOME",
    "Integrin-B3" = "INTEGRIN_BETA3_CP",
    "VEGF VEGFR" = "VEGF_VEGFR_REACTOME"
  ),
  Estimate = c(
    "Immune infiltration" = "IMMUNE_ESTIMATE",
    "Stromal infiltration" = "STROMAL_ESTIMATE"
  ),
  Immune = c(
    "Immune response" = "IMMUNE_RESP_GO_BP",
    "PD1 activation" = "PD1_REACTOME",
    "NK cell infiltration" = "IMMUNE_NKC_BREAST",
    "TH1 infiltration" = "IMMUNE_TH1_GALON",
    "TFH infiltration" = "IMMUNE_THF_BREAST",
    "TH17 activation" = "IMMUNE_TH17_GOUNARI",
    "Treg activation" = "IMMUNE_TREG_GALON",
    "Complement activation" = "COMPLEMENT_COAG_KEGG"
  ),
  Metabolism = c(
    "Sugar amino nucleotide" = "AMINO_SUGAR_NUCLEO_METAB_KEGG",
    "Glucose pentose" = "PENTOSE_GLUC_METAB_KEGG",
    "Fructose mannose" = "FRUTOSE_MANNOSE_METAB_KEGG",
    "Galactose" = "GALACTOSE_METAB_KEGG",
    "Glutamine" = "GLUTAMINE_GO_BP",
    "Glutathione" = "GLUTATHIONE_KEGG",
    "Nitrogen" = "NITROGEN_METAB_KEGG",
    "Glycerophospholipid" = "GLYCEROPHOSPHOLIPID_GO_BP",
    "Lysophospholipid" = "LYSOPHOSPHOLIPID_PID",
    "Fatty acid" = "FATTY_ACID_METAB_KEGG"
  )
)

source("src/cohort_figure_style.R")
cohort_cluster_colors <- list(BRCA=unname(cohort_palette("BRCA")),CRC=unname(cohort_palette("CRC")))
annotation_col <- data.frame(
  Cluster = factor(cluster_names, levels = cluster_names),
  row.names = cluster_names
)
annotation_colors <- list(
  Cluster = setNames(
    rep(cohort_cluster_colors[[cohort]], length.out = length(cluster_names)),
    cluster_names
  )
)
heatmap_colors <- grDevices::colorRampPalette(c("#92C5DE", "#FFFFFF", "#F4A582"))(100)
panels <- list()

for (group_name in names(pathway_groups)) {
  requested <- pathway_groups[[group_name]]
  keep <- unname(requested) %in% rownames(score_matrix)
  requested <- requested[keep]
  if (length(requested) == 0) {
    next
  }
  panel_matrix <- score_matrix[unname(requested), , drop = FALSE]
  rownames(panel_matrix) <- names(requested)
  panels[[group_name]] <- pheatmap::pheatmap(
    panel_matrix,
    main = NA,
    color = heatmap_colors,
    breaks = seq(-2, 2, length.out = 101),
    legend = FALSE,
    cluster_rows = FALSE,
    cluster_cols = FALSE,
    annotation_col = annotation_col,
    annotation_colors = annotation_colors,
    annotation_names_col = FALSE,


    annotation_legend = FALSE,
    show_colnames = TRUE,
    angle_col = 0,
    fontsize_col = 8,
    fontsize = 9,


    cellwidth = 24,
    cellheight = 24,
    border_color = "white",
    na_col = "grey90",
    silent = TRUE
  )
}

if (length(panels) == 0) {
  stop("None of the requested pathways were found in the enrichment results")
}


legend_plot <- ggplot2::ggplot(
  data.frame(x = 1, y = 1, score = 0),
  ggplot2::aes(x = x, y = y, fill = score)
) +
  ggplot2::geom_tile() +
  ggplot2::scale_fill_gradientn(
    colours = c("#92C5DE", "#FFFFFF", "#F4A582"),
    limits = c(-2, 2),
    breaks = c(-2, -1, 0, 1, 2),
    name = "Signed\n-log10(p)"
  ) +
  ggplot2::theme_void() +
  ggplot2::theme(
    legend.position = "right",
    legend.title = ggplot2::element_text(size = 10),
    legend.text = ggplot2::element_text(size = 9),
    legend.key.height = grid::unit(1.2, "cm")
  )
shared_legend <- cowplot::get_legend(legend_plot)


cluster_legend_data <- data.frame(
  Cluster = factor(cluster_names, levels = cluster_names),
  x = 1,
  y = seq_along(cluster_names)
)
cluster_legend_plot <- ggplot2::ggplot(
  cluster_legend_data,
  ggplot2::aes(x = x, y = y, fill = Cluster)
) +
  ggplot2::geom_tile(width = 0.75, height = 0.75) +
  ggplot2::scale_fill_manual(
    values = annotation_colors$Cluster,
    breaks = cluster_names,
    labels = sub("^Cluster", "Cluster ", cluster_names),
    name = "IMGF cluster"
  ) +
  ggplot2::guides(fill = ggplot2::guide_legend(
    ncol = 1,
    byrow = TRUE,
    override.aes = list(colour = NA)
  )) +
  ggplot2::theme_void() +
  ggplot2::theme(
    legend.position = "right",
    legend.title = ggplot2::element_text(size = 10),
    legend.text = ggplot2::element_text(size = 9),
    legend.key.size = grid::unit(0.55, "cm")
  )
cluster_legend <- cowplot::get_legend(cluster_legend_plot)

combined_legends <- cowplot::plot_grid(
  shared_legend,
  cluster_legend,
  ncol = 2,
  rel_widths = c(1, 1.15),
  align = "h"
)
legend_panel <- cowplot::ggdraw() +
  cowplot::draw_plot(combined_legends, x = 0.08, y = 0.16, width = 0.84, height = 0.68)
plot_items <- c(lapply(panels, function(panel) panel$gtable), list(legend_panel))
panel_labels <- NULL

combined_plot <- cowplot::plot_grid(
  plotlist = plot_items,
  labels = panel_labels,
  ncol = 2,
  align = "v"
)

grDevices::png(figure_path, width = 3000, height = 3000, res = 240)
print(combined_plot)
grDevices::dev.off()

pdf_path <- sub("\\.png$", ".pdf", figure_path, ignore.case = TRUE)
if (identical(pdf_path, figure_path)) {
  pdf_path <- paste0(figure_path, ".pdf")
}
grDevices::pdf(pdf_path, width = 12.5, height = 12.5, onefile = TRUE)
print(combined_plot)
grDevices::dev.off()

writeLines(
  c(
    paste("samples", ncol(expression_matrix), sep = "="),
    paste("genes", nrow(expression_matrix), sep = "="),
    paste("clusters", length(clusters), sep = "="),
    paste("gene_sets", length(gene_sets), sep = "="),
    paste("panels", paste(names(panels), collapse = ","), sep = "=")
  ),
  file.path(results_dir, "functional_heatmap_summary.txt")
)

if (cohort == "BRCA") {

  code <- system2("D:/Mysoftware/R/R-4.3.1/bin/Rscript.exe", c(
    "--vanilla", "src/brca_formal_plot.R", "--task", "pathways",
    "--results-dir", shQuote(dirname(results_dir)),
    "--figures-dir", shQuote(dirname(figure_path))
  ))
  if (code != 0) stop("Formal BRCA pathway rendering failed")
}
