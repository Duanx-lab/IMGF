validate_matrix <- function(x) {
  if (!is.matrix(x) || !is.numeric(x) || any(!is.finite(x)))
    stop("Input must be a finite numeric matrix")
  if (is.null(rownames(x)) || anyDuplicated(rownames(x)) || any(rownames(x) == ""))
    stop("Sample IDs must be present and unique")
}

standardize <- function(x) {
  validate_matrix(x)
  s <- apply(x, 2, sd)
  keep <- is.finite(s) & s > 0
  removed <- colnames(x)[!keep]
  if (!any(keep)) stop("No variable features remain")
  x <- x[, keep, drop=FALSE]
  x <- sweep(sweep(x, 2, colMeans(x), "-"), 2, s[keep], "/")
  list(data=x, removed=removed)
}

affs <- function(x) {
  validate_matrix(x)
  local_neighbor <- 5L
  if (nrow(x) <= local_neighbor)
    stop("The code_integrao kernel requires at least six samples for the fifth non-self neighbor")
  dota <- rowSums(x*x) / 2
  dis <- 2 * (outer(dota, dota, "+") - tcrossprod(x))
  dis[dis < 0] <- 0
  distances <- sqrt(dis)
  diag(distances) <- Inf
  s <- apply(distances, 1, function(z)
    sort(z, partial=local_neighbor)[local_neighbor])
  if (any(!is.finite(s)) || any(s <= 0)) stop("Invalid or zero local kernel bandwidth")
  scaled_distance <- dis / outer(s, s)


  max_exponent <- -log(.Machine$double.xmin)
  km <- exp(-pmin(scaled_distance, max_exponent))
  dimnames(km) <- list(rownames(x), rownames(x))
  km
}

scaling_normalization <- function(P_mat, common_patients, total_samples_current_modality) {
  tau <- length(common_patients) / total_samples_current_modality
  off <- P_mat
  diag(off) <- 0
  denom <- 2 * rowSums(off)
  ans <- matrix(0, nrow(P_mat), ncol(P_mat), dimnames=dimnames(P_mat))
  valid <- denom > 0
  ans[valid, ] <- sweep(off[valid, , drop=FALSE], 1, denom[valid], "/") * tau
  diag(ans) <- 1 - 0.5 * tau
  ans
}

stable_normalization <- function(x) {
  validate_matrix(x)
  if (nrow(x) != ncol(x) || !identical(rownames(x), colnames(x)))
    stop("Normalization requires matching graph row and column IDs")
  if (any(x < -1e-12)) stop("Similarity graph contains negative values")
  x[x < 0] <- 0
  off <- x
  diag(off) <- 0
  denom <- 2 * rowSums(off)
  denom[denom <= 0] <- 1
  normalized <- sweep(x, 1, denom, "/")
  diag(normalized) <- 0.5
  normalized <- (normalized + t(normalized)) / 2
  dimnames(normalized) <- dimnames(x)
  normalized
}

knn_sparsify <- function(x, knn=20) {
  validate_matrix(x)
  if (nrow(x) != ncol(x) || !identical(rownames(x), colnames(x)))
    stop("KNN sparsification requires matching graph row and column IDs")
  if (length(knn) != 1 || !is.finite(knn) || knn < 1 || knn != as.integer(knn))
    stop("KNN size must be a positive integer")
  keep <- min(as.integer(knn), nrow(x))
  sparse <- matrix(0, nrow(x), ncol(x), dimnames=dimnames(x))
  for (i in seq_len(nrow(x))) {
    neighbors <- order(x[i, ], decreasing=TRUE, na.last=NA)[seq_len(keep)]
    sparse[i, neighbors] <- x[i, neighbors]
  }
  degree <- rowSums(sparse)
  if (any(!is.finite(degree)) || any(degree <= 0))
    stop("KNN sparsification produced an empty row")
  sparse <- sweep(sparse, 1, degree, "/")
  sparse <- sparse + t(sparse)
  dimnames(sparse) <- dimnames(x)
  sparse
}

integrAO_fusion <- function(graphs_list, iterations=5, trace_dir=NULL, knn=20) {
  if (length(graphs_list) < 2) stop("Fusion requires at least two modalities")
  for (g in graphs_list) {
    validate_matrix(g)
    if (nrow(g) != ncol(g) || !identical(rownames(g), colnames(g)))
      stop("Graph row and column IDs must match")
  }
  graph_names <- names(graphs_list)
  graphs_list <- lapply(graphs_list, function(g)
    knn_sparsify(stable_normalization(g), knn))
  names(graphs_list) <- graph_names
  common <- Reduce(intersect, lapply(graphs_list, rownames))
  cat("Common samples:", length(common), "\n")
  trace <- data.frame()
  for (iteration in seq_len(iterations)) {
    updated <- vector("list", length(graphs_list))
    names(updated) <- names(graphs_list)
    for (m in seq_along(graphs_list)) {
      current <- graphs_list[[m]]
      ids <- rownames(current)
      total <- matrix(0, length(ids), length(ids), dimnames=list(ids, ids))
      idx <- match(common, ids)
      for (k in setdiff(seq_along(graphs_list), m)) {
        aligned <- total * 0
        if (length(common)) aligned[idx, idx] <- graphs_list[[k]][common, common, drop=FALSE]
        scaled <- scaling_normalization(aligned, common, length(ids))
        term <- current %*% scaled %*% t(current)
        total <- total + stable_normalization(term)
      }
      updated[[m]] <- knn_sparsify(total / (length(graphs_list)-1), knn)
      if (any(!is.finite(updated[[m]]))) stop(paste("Nonfinite fusion at iteration", iteration))
      trace <- rbind(trace, data.frame(iteration=iteration, modality=names(graphs_list)[m],
                      minimum=min(updated[[m]]), maximum=max(updated[[m]]),
                      nonzero_fraction=sum(updated[[m]] != 0) / length(updated[[m]])))
    }
    graphs_list <- updated
    if (!is.null(trace_dir)) write.csv(trace, file.path(trace_dir, "fusion_trace.csv"), row.names=FALSE)
  }
  graphs_list
}

run_fusion_files <- function(input_dir, output_dir, iterations, knn) {
  dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)
  datasets <- lapply(1:3, function(i) {
    x <- as.matrix(read.delim(file.path(input_dir, paste0("view", i, ".tsv")),
                            row.names=1, check.names=FALSE))
    storage.mode(x) <- "double"
    x
  })
  t0 <- proc.time()[[3]]
  prep <- lapply(datasets, standardize)
  exclusions <- do.call(rbind, lapply(1:3, function(i)
    data.frame(modality=rep(i, length(prep[[i]]$removed)), feature=prep[[i]]$removed)))
  write.csv(exclusions, file.path(output_dir, "removed_features.csv"), row.names=FALSE)
  graphs <- lapply(prep, function(p) affs(p$data))
  names(graphs) <- c("mRNA", "Protein", "Methyl")
  preprocessing_seconds <- proc.time()[[3]]-t0
  for (i in 1:3) write.csv(graphs[[i]], file.path(output_dir, paste0("affinity", i, ".csv")))
  tf <- proc.time()[[3]]
  fused <- integrAO_fusion(graphs, iterations, output_dir, knn)
  fusion_seconds <- proc.time()[[3]]-tf
  compute_seconds <- preprocessing_seconds+fusion_seconds
  for (i in 1:3) write.csv(fused[[i]], file.path(output_dir, paste0("fused", i, ".csv")))
  write.csv(data.frame(fusion_seconds=fusion_seconds, r_compute_seconds=compute_seconds),
            file.path(output_dir, "r_timing.csv"), row.names=FALSE)
}

run_affs_file <- function(input_file, output_file) {
  x <- as.matrix(read.csv(input_file, row.names=1, check.names=FALSE))
  storage.mode(x) <- "double"
  graph <- affs(x)
  write.csv(graph, output_file)
}

if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly=TRUE)
  if (length(args) == 3 && identical(args[1], "--affs")) {
    run_affs_file(args[2], args[3])
  } else if (length(args) == 4) {
    run_fusion_files(args[1], args[2], as.integer(args[3]), as.integer(args[4]))
  } else {
    stop(paste(
      "Usage: code_integrao_fusion.R INPUT OUTPUT ITERATIONS KNN",
      "or code_integrao_fusion.R --affs INPUT_CSV OUTPUT_CSV"
    ))
  }
}
