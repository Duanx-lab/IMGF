cohort_palette <- function(cohort, root=".") {
  config <- jsonlite::read_json(file.path(root,"config/cohort_cluster_colors.json"),simplifyVector=TRUE)
  colors <- config[[toupper(cohort)]]
  if(is.null(colors)) stop("No configured cohort palette")
  colors <- unlist(colors,use.names=TRUE)
  if(anyDuplicated(names(colors)) || anyDuplicated(toupper(colors))) stop("Invalid cluster palette")
  colors
}


cohort_typography <- function(root=".") {
  profile <- jsonlite::read_json(file.path(root,"config/cohort_figure_typography.json"),simplifyVector=TRUE)
  stopifnot(identical(profile$family,"Arial"),profile$axis_text_pt>=5,
            profile$axis_title_pt>=5,profile$legend_text_pt>=5)
  profile
}
