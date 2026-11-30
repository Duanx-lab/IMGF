options(stringsAsFactors=FALSE,warn=1)
local_library <- Sys.getenv('IMGF_R_LIBRARY','')
if(nzchar(local_library)) .libPaths(c(local_library,.libPaths()))
args <- commandArgs(trailingOnly=TRUE)
if(length(args)!=2L) stop('Usage: plot_formal_survival_comparison.R <comparison.csv> <figure.pdf>')
stopifnot(all(vapply(c('ggplot2','patchwork','jsonlite'),requireNamespace,logical(1),quietly=TRUE)))
suppressPackageStartupMessages(library(ggplot2))
suppressPackageStartupMessages(library(patchwork))
cohorts <- c('ACC','BRCA1','CRC','GBM','CGGA_LGG','HNSC')
labels <- setNames(c('ACC','BRCA1','CRC','GBM','CGGA-LGG','HNSC'),cohorts)
methods <- c('IMGF','IntegrAO','MSNE','NEMO')
ratios <- c('0.4','0.5','0.6','0.7')
ks <- setNames(c(8L,5L,4L,6L,5L,6L),cohorts)
raw <- read.csv(args[[1]],check.names=FALSE)
stopifnot(nrow(raw)==24L,!anyDuplicated(raw[c('cohort','method')]),
          setequal(raw$cohort,cohorts),setequal(raw$method,methods),
          all(raw$selected_k==ks[raw$cohort]))
data <- do.call(rbind,lapply(ratios,function(ratio) {
  data.frame(raw[c('cohort','selected_k','method')],overlap=ratio,
             p_value=raw[[paste0('p_overlap_',ratio)]])
}))
if(nrow(data)!=96L || any(!is.finite(data$p_value)) || any(data$p_value<=0 | data$p_value>1)) {
  stop('Expected 96 finite P values in (0,1].')
}
data$score <- -log10(data$p_value)
if(any(data$score>10)) stop('A score exceeds the frozen 0-10 display range; review the scale explicitly.')
data$cohort <- factor(data$cohort,levels=cohorts)
data$method <- factor(data$method,levels=methods)
colours <- c(IMGF='#3B73B9',IntegrAO='#E6863B',MSNE='#4FA3A5',NEMO='#8A7AAE')
shapes <- c(IMGF=16L,IntegrAO=15L,MSNE=17L,NEMO=18L)
threshold <- -log10(.05)
axis_labels <- function(values) vapply(values,function(value) {
  if(abs(value-threshold)<1e-8) 'P=0.05' else format(value,trim=TRUE,scientific=FALSE)
},character(1))
plots <- lapply(ratios,function(ratio) {
  ggplot(data[data$overlap==ratio,],aes(cohort,score,colour=method,shape=method,group=method)) +
    geom_line(linewidth=.5,linetype='dashed',alpha=.85) +
    geom_point(size=2.5,stroke=.6) +
    geom_hline(yintercept=threshold,colour='#d62728',linetype='dashed',linewidth=.45,show.legend=FALSE) +
    scale_colour_manual(values=colours,breaks=methods,drop=FALSE) +
    scale_shape_manual(values=shapes,breaks=methods,drop=FALSE) +
    scale_x_discrete(drop=FALSE,labels=labels) +
    scale_y_continuous(limits=c(0,10),breaks=sort(c(seq(0,10,2),threshold)),
      labels=axis_labels,minor_breaks=NULL,expand=expansion(mult=c(.015,.025))) +
    labs(title=paste('Overlap ratio =',ratio),x=NULL,y='-log10(P)',colour='Method',shape='Method') +
    theme_classic(base_size=9.6,base_family='Arial') +
    theme(plot.title=element_text(size=10.8,face='bold',hjust=.5,margin=margin(b=7)),
      plot.subtitle=element_blank(),plot.tag=element_blank(),plot.caption=element_blank(),
      axis.title.y=element_text(size=9.6,margin=margin(r=5)),
      axis.text=element_text(size=8.4,colour='black'),
      axis.text.x=element_text(angle=35,hjust=1,vjust=1),
      axis.line=element_line(linewidth=.4),axis.ticks=element_line(linewidth=.35),
      panel.grid.major.y=element_line(colour='#dddddd',linewidth=.25),
      legend.position='bottom',legend.title=element_text(size=9.6),
      legend.text=element_text(size=8.4),legend.key.width=grid::unit(13,'pt'),
      legend.spacing.x=grid::unit(3,'pt'),plot.margin=margin(6,7,6,5)) +
    guides(colour=guide_legend(nrow=1,override.aes=list(alpha=1)),shape=guide_legend(nrow=1))
})
for(i in seq_along(plots)) {
  built <- ggplot_build(plots[[i]])
  expected <- data[data$overlap==ratios[i],]
  stopifnot(nrow(built$data[[2]])==24L,all(built$data[[1]]$linetype=='dashed'))
  for(j in seq_len(nrow(expected))) {
    row <- expected[j,]
    point <- built$data[[2]]
    point <- point[as.numeric(point$x)==match(as.character(row$cohort),cohorts) &
                   point$colour==colours[as.character(row$method)] &
                   point$shape==shapes[as.character(row$method)],]
    stopifnot(nrow(point)==1L,abs(point$y-row$score)<1e-12)
  }
}
figure <- wrap_plots(plots,ncol=2,guides='collect') & theme(legend.position='bottom')
dir.create(dirname(args[[2]]),recursive=TRUE,showWarnings=FALSE)
grDevices::cairo_pdf(args[[2]],width=183/25.4,height=165/25.4,family='Arial',onefile=TRUE)
print(figure)
grDevices::dev.off()
audit_path <- file.path(dirname(args[[2]]),'..','formal_figure_audit.json')
jsonlite::write_json(list(points=96L,all_coordinates_verified=TRUE,
  cohorts=cohorts,overlap_ratios=ratios,selected_k=as.list(ks),
  source_md5=unname(tools::md5sum(args[[1]])),pdf_md5=unname(tools::md5sum(args[[2]])),
  y_limits=c(0,10),reference_P=.05,method_lines='dashed',
  statistics='One fixed-seed run; unadjusted global log-rank P values.'),
  audit_path,pretty=TRUE,auto_unbox=TRUE)
cat('Saved:',args[[2]],'\n')
