args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5) {
  stop("Usage: xgboost_classifier.R TRAIN_CSV TEST_CSV OUTPUT_CSV SEED ROUNDS")
}
if (!requireNamespace("xgboost", quietly = TRUE)) {
  stop("The R xgboost package is not installed")
}

train <- read.csv(args[1], check.names = FALSE)
test <- read.csv(args[2], check.names = FALSE)
label <- train[[ncol(train)]]
train <- train[, -ncol(train), drop = FALSE]
levels_original <- sort(unique(label))
label_integer <- match(label, levels_original) - 1L

set.seed(as.integer(args[4]))
dtrain <- xgboost::xgb.DMatrix(as.matrix(train), label = label_integer)
dtest <- xgboost::xgb.DMatrix(as.matrix(test))
model <- xgboost::xgb.train(
  params = list(
    objective = "multi:softmax",
    num_class = length(levels_original),
    max_depth = 4L,
    eta = 0.1,
    subsample = 0.8,
    nthread = 1L
  ),
  data = dtrain,
  nrounds = as.integer(args[5]),
  verbose = 0
)
prediction_integer <- as.integer(predict(model, dtest)) + 1L
prediction <- levels_original[prediction_integer]
write.csv(data.frame(prediction = prediction), args[3], row.names = FALSE)
