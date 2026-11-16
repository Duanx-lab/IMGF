args <- commandArgs(trailingOnly=TRUE)
source(file.path(args[1], "src", "code_integrao_fusion.R"))
reference <- new.env()
expressions <- parse(args[2], encoding="latin1")
for (expr in expressions) {
  if (is.call(expr) && identical(expr[[1]], as.name("<-")) &&
      as.character(expr[[2]])[1] %in% c("affs", "integrAO_fusion", "scaling_normalization")) {
    eval(expr, reference)
  }
}
set.seed(42)
x <- matrix(rnorm(60), 10, 6, dimnames=list(paste0("s", 1:10), paste0("f", 1:6)))
manual_affs_k5 <- function(y) {
  d <- as.matrix(dist(y))
  diag(d) <- Inf
  s <- apply(d, 1, function(z) sort(z, partial=5L)[5L])
  squared_distance <- as.matrix(dist(y))^2
  exponent <- squared_distance / outer(s, s)
  exp(-pmin(exponent, -log(.Machine$double.xmin)))
}
stopifnot(isTRUE(all.equal(unname(affs(x)), unname(manual_affs_k5(x)), tolerance=1e-12)))
kernel <- affs(x)
extreme <- matrix(c(0, 1e-10, 2e-10, 3e-10, 4e-10, 1), ncol=1,
                  dimnames=list(paste0("e", 1:6), "feature"))
stopifnot(all(affs(extreme) > 0))
common <- rownames(kernel)[1:6]
stopifnot(isTRUE(all.equal(unname(scaling_normalization(kernel, common, nrow(kernel))),
                           unname(reference$scaling_normalization(kernel, common, nrow(kernel))),
                           tolerance=1e-12)))
datasets <- list(a=x, b=x[c(1:6, 8:10), ], c=x[c(1:5, 7:10), ])
graphs <- lapply(datasets, function(d) affs(d) / 10)
for (n in c(1, 3, 5)) {
  actual <- integrAO_fusion(graphs, n, knn=4)
  stopifnot(all(vapply(actual, function(g) identical(rownames(g), colnames(g)), logical(1))))
  stopifnot(all(vapply(actual, function(g) all(is.finite(g)), logical(1))))
  stopifnot(all(vapply(actual, function(g) isTRUE(all.equal(g, t(g), tolerance=1e-12)), logical(1))))
  stopifnot(all(vapply(actual, function(g) sum(g != 0) <= 2 * nrow(g) * 4, logical(1))))
}
reordered <- lapply(graphs, function(g) {p <- sample(nrow(g)); g[p,p]})
result <- integrAO_fusion(reordered, 3, knn=4)
expected <- integrAO_fusion(graphs, 3, knn=4)
for (i in 1:3) stopifnot(isTRUE(all.equal(result[[i]][rownames(expected[[i]]), colnames(expected[[i]])], expected[[i]], tolerance=1e-11)))
disjoint <- graphs
for (i in 1:3) dimnames(disjoint[[i]]) <- rep(list(paste0(i, "_", rownames(disjoint[[i]]))), 2)
disjoint_result <- integrAO_fusion(disjoint, 2, knn=4)
stopifnot(all(vapply(disjoint_result, function(g) all(is.finite(g)), logical(1))))
normalized <- stable_normalization(graphs[[1]])
stopifnot(isTRUE(all.equal(normalized, t(normalized), tolerance=1e-12)))
sparse <- knn_sparsify(normalized, 4)
stopifnot(all(rowSums(sparse) > 0), sum(sparse != 0) <= 2 * nrow(sparse) * 4)
constant <- cbind(x, constant=1)
stopifnot(identical(standardize(constant)$removed, "constant"))
bad <- x; rownames(bad)[1] <- rownames(bad)[2]
stopifnot(inherits(try(affs(bad), silent=TRUE), "try-error"))
bad <- x; bad[1,1] <- NA_real_
stopifnot(inherits(try(standardize(bad), silent=TRUE), "try-error"))
bad <- x * 0
stopifnot(inherits(try(affs(bad), silent=TRUE), "try-error"))
affs_input <- tempfile(fileext=".csv")
affs_output <- tempfile(fileext=".csv")
write.csv(x[, 1:3], affs_input)
run_affs_file(affs_input, affs_output)
affs_from_file <- as.matrix(read.csv(affs_output, row.names=1, check.names=FALSE))
stopifnot(isTRUE(all.equal(affs_from_file, affs(x[, 1:3]), tolerance=1e-12)))
unlink(c(affs_input, affs_output))
cat("PASS: code_integrao kernels, stabilized fusion, IDs, permutation, unequal sizes, no overlap, affs file mode, constant features, invalid inputs\n")
