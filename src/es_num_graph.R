es.num.graph <- function(W, NUMC = 2:8) {
  W <- as.matrix(W)
  storage.mode(W) <- "double"

  if (nrow(W) != ncol(W)) {
    stop("W must be a square affinity matrix.")
  }
  if (any(!is.finite(W))) {
    stop("W contains non-finite values.")
  }
  if (any(W < -sqrt(.Machine$double.eps))) {
    stop("W contains negative affinity values.")
  }

  NUMC <- sort(unique(as.integer(NUMC)))
  if (any(NUMC == 1L)) {
    warning("The estimator assumes that there is more than one cluster.")
    NUMC <- NUMC[NUMC > 1L]
  }
  if (length(NUMC) < 2L) {
    stop("At least two candidate cluster counts greater than one are required.")
  }
  if (min(NUMC) < 2L || max(NUMC) >= nrow(W)) {
    stop("Candidate cluster counts must be between 2 and nrow(W) - 1.")
  }

  W <- (W + t(W)) / 2
  W[W < 0] <- 0
  diag(W) <- 0

  degs <- rowSums(W)
  degs[degs == 0] <- .Machine$double.eps
  D <- diag(degs)
  L <- D - W
  Di <- diag(1 / sqrt(degs))
  L <- Di %*% L %*% Di

  eigs <- eigen(L, symmetric = TRUE)
  eigs_order <- order(eigs$values)
  eigs$values <- eigs$values[eigs_order]
  eigs$vectors <- eigs$vectors[, eigs_order, drop = FALSE]

  quality <- numeric(length(NUMC))
  for (c_index in seq_along(NUMC)) {
    ck <- NUMC[c_index]
    UU <- eigs$vectors[, seq_len(ck), drop = FALSE]


    EigenvectorsDiscrete <- .discretisation(UU)[[1]]
    EigenVectors <- EigenvectorsDiscrete^2
    ordering <- do.call(order, lapply(
      seq_len(ncol(EigenVectors)),
      function(i) EigenVectors[, i]
    ))
    temp1 <- EigenVectors[ordering, , drop = FALSE]
    temp1 <- t(apply(temp1, 1, sort, decreasing = TRUE))

    eigengap_ratio <- (1 - eigs$values[ck + 1]) /
      (1 - eigs$values[ck] + .Machine$double.eps)
    separation_term <- sum(
      diag(1 / (temp1[, 1] + .Machine$double.eps)) %*%
        temp1[, seq_len(max(2, ck - 1)), drop = FALSE]
    )
    quality[c_index] <- eigengap_ratio * separation_term
  }

  score_order <- order(quality)
  result <- list(
    first = NUMC[score_order[1]],
    second = NUMC[score_order[2]],
    value = quality
  )
  return(result)
}


.discretisationEigenVectorData <- function(eigenVector) {
  Y <- matrix(0, nrow(eigenVector), ncol(eigenVector))
  maxi <- function(x) {
    i <- which(x == max(x))
    return(i[1])
  }
  j <- apply(eigenVector, 1, maxi)
  Y[cbind(seq_len(nrow(eigenVector)), j)] <- 1
  return(Y)
}


.discretisation <- function(eigenVectors) {
  normalize <- function(x) x / sqrt(sum(x^2))
  eigenVectors <- t(apply(eigenVectors, 1, normalize))

  n <- nrow(eigenVectors)
  k <- ncol(eigenVectors)
  R <- matrix(0, k, k)
  R[, 1] <- t(eigenVectors[round(n / 2), ])

  mini <- function(x) {
    i <- which(x == min(x))
    return(i[1])
  }

  c_value <- matrix(0, n, 1)
  for (j in 2:k) {
    c_value <- c_value + abs(eigenVectors %*% matrix(R[, j - 1], k, 1))
    i <- mini(c_value)
    R[, j] <- t(eigenVectors[i, ])
  }

  lastObjectiveValue <- 0
  for (i in 1:20) {
    eigenDiscrete <- .discretisationEigenVectorData(eigenVectors %*% R)
    svde <- svd(t(eigenDiscrete) %*% eigenVectors)
    U <- svde[["u"]]
    V <- svde[["v"]]
    S <- svde[["d"]]

    NcutValue <- 2 * (n - sum(S))
    if (abs(NcutValue - lastObjectiveValue) < .Machine$double.eps) {
      break
    }
    lastObjectiveValue <- NcutValue
    R <- V %*% t(U)
  }

  return(list(discrete = eigenDiscrete, continuous = eigenVectors))
}
