args <- commandArgs(trailingOnly=TRUE)
if (!(length(args) %in% c(6, 7)))
  stop("Usage: generate_data.R OUTPUT N K DELTA P_DMP SEED [CLUSTER_PROPORTIONS_CSV]")
suppressMessages(library(InterSIM))
out <- args[1]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
set.seed(as.integer(args[6]))
k <- as.integer(args[3])
cluster_proportions <- if (length(args) == 7) {
  as.numeric(strsplit(args[7], ",", fixed=TRUE)[[1]])
} else {
  rep(1/k, k)
}
if (length(cluster_proportions) != k || any(!is.finite(cluster_proportions)) ||
    any(cluster_proportions <= 0) || abs(sum(cluster_proportions) - 1) > 1e-8)
  stop("Cluster proportions must contain K positive finite values summing to 1")
res <- InterSIM(n.sample=as.integer(args[2]),
  cluster.sample.prop=cluster_proportions,
  delta.methyl=as.numeric(args[4]), delta.expr=as.numeric(args[4]),
  delta.protein=as.numeric(args[4]), p.DMP=as.numeric(args[5]),
  do.plot=FALSE, sample.cluster=FALSE, feature.cluster=FALSE)
for (name in c("methyl", "expr", "protein")) {
  mat <- res[[paste0("dat.", name)]]
  if (is.null(rownames(mat))) rownames(mat) <- paste0("subject", seq_len(nrow(mat)))
  if (is.null(colnames(mat))) colnames(mat) <- paste0("feature", seq_len(ncol(mat)))
  file <- switch(name, methyl="omics1.txt", expr="omics2.txt", protein="omics3.txt")
  write.table(t(mat), file.path(out, file), sep="\t", quote=FALSE, col.names=NA)
}
write.table(res$clustering.assignment, file.path(out, "clusters.txt"),
            sep="\t", quote=TRUE, row.names=TRUE, col.names=NA)
writeLines(capture.output(sessionInfo()), file.path(out, "r_session.txt"))
