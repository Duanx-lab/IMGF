.libPaths(c("D:/integrAO/vs/tools/R/figure_pdf_library",.libPaths()))
options(stringsAsFactors=FALSE,warn=1)
if(!"Arial" %in% names(grDevices::pdfFonts()))
  grDevices::pdfFonts(Arial=grDevices::pdfFonts("Helvetica")[[1]])
for(pkg in c("ggplot2","jsonlite","survival","patchwork","ComplexHeatmap","circlize","pdftools",
             "MOSD","survminer","cowplot","scales")) {
  if(!requireNamespace(pkg,quietly=TRUE)) stop(paste("Missing R package:",pkg))
}
suppressPackageStartupMessages(library(ggplot2))
source("src/cohort_figure_style.R")
palette <- cohort_palette("BRCA")
fonts <- cohort_typography()
text_mm <- function(pt) pt/(72.27/25.4)
stopifnot(identical(unname(palette),c("#374E55FF","#DF8F44FF","#00A1D5FF","#B24745FF","#79AF97FF")))
args <- commandArgs(trailingOnly=TRUE)
argument <- function(name,default=NULL) {
  pos <- match(paste0("--",name),args)
  if(is.na(pos)) return(default)
  args[[pos+1L]]
}
task <- argument("task")
results <- argument("results-dir","BRCA/results/downstream")
figures <- argument("figures-dir","BRCA/figures/downstream")
dir.create(figures,recursive=TRUE,showWarnings=FALSE)
qa <- argument("qa-dir","BRCA/reports/figure_QA")
dir.create(qa,recursive=TRUE,showWarnings=FALSE)
theme_brca <- theme_classic(base_size=fonts$base_pt,base_family=fonts$family)+
  theme(axis.text=element_text(size=fonts$axis_text_pt,colour="black"),axis.title=element_text(size=fonts$axis_title_pt),
        plot.title=element_blank(),plot.subtitle=element_blank(),plot.tag=element_blank(),
        legend.title=element_text(size=fonts$legend_title_pt),legend.text=element_text(size=fonts$legend_text_pt),
        plot.margin=margin(8,8,6,6))
pam_colors <- c(Basal="#66C2A5",Her2="#FC8D62",LumA="#8DA0CB",LumB="#E78AC3",Normal="#A6D854",Unknown="#D9D9D9")
read_table <- function(path,...) read.csv(path,check.names=FALSE,stringsAsFactors=FALSE,...)

save_pdf <- function(plot,path,width=183,height=150,draw=FALSE,class_colours=palette) {
  dir.create(dirname(path),recursive=TRUE,showWarnings=FALSE)
  grDevices::cairo_pdf(path,width=width/25.4,height=height/25.4,family="Arial",bg="white")
  if(draw) plot() else print(plot)
  invisible(grDevices::dev.off())
  bytes <- readBin(path,"raw",n=file.info(path)[["size"]])
  text <- pdftools::pdf_data(bytes,font_info=TRUE)[[1]]
  size <- pdftools::pdf_pagesize(bytes)
  stopifnot(nrow(text)>0,all(text$font_size>=5),all(text$x>=-0.5),all(text$y>=-0.5),
            all(text$x+text$width<=size$width+0.5),all(text$y+text$height<=size$height+0.5))
  stem <- basename(sub("\\.pdf$","",path))
  write.csv(text,file.path(qa,paste0(stem,"_text_bounds.csv")),row.names=FALSE)
  jsonlite::write_json(list(file=path,pages=pdftools::pdf_info(bytes)$pages,
    minimum_font_pt=min(text$font_size),all_text_within_page=TRUE,palette=as.list(class_colours),
    backend="R",width_mm=width,height_mm=height,
    actual_width_pt=size$width,actual_height_pt=size$height,
    typography_profile="config/cohort_figure_typography.json"),file.path(qa,paste0(stem,"_QA.json")),
    auto_unbox=TRUE,pretty=TRUE,digits=NA)
  pdftools::pdf_convert(bytes,format="png",pages=1,dpi=180,
    filenames=file.path(qa,paste0(stem,"_%d.png")),verbose=FALSE)
  legacy_png <- sub("\\.pdf$",".png",path)
  if(file.exists(legacy_png)) suppressWarnings(pdftools::pdf_convert(bytes,format="png",pages=1,dpi=300,
    filenames=legacy_png,verbose=FALSE))
  cat("Saved",path,"\n")
}

km_plot <- function(d,path,time_col,event_col,cluster_col,expected_p=NULL,endpoint="Survival probability (%)") {
  stopifnot(all(is.finite(d[[time_col]])),all(d[[time_col]]>=0),all(d[[event_col]] %in% 0:1),!anyDuplicated(d$sample_id))
  d$time <- d[[time_col]];d$event <- d[[event_col]];d$cluster <- as.integer(d[[cluster_col]])
  groups <- sort(unique(d$cluster));stopifnot(length(groups)>=2,all(groups %in% 1:5))
  colors <- palette[as.character(groups)]
  curves <- list();censors <- list()
  for(i in seq_along(groups)) {
    group <- groups[i];z <- d[d$cluster==group,]
    fit <- survival::survfit(survival::Surv(time,event)~1,data=z)
    curves[[i]] <- data.frame(time=c(0,fit$time),probability=c(1,fit$surv),cluster=as.character(group))
    keep <- fit$n.censor>0
    censors[[i]] <- data.frame(time=fit$time[keep],probability=fit$surv[keep],cluster=as.character(group))
  }
  curve <- do.call(rbind,curves);censor <- do.call(rbind,censors)
  test <- survival::survdiff(survival::Surv(time,event)~cluster,data=d)
  pvalue <- stats::pchisq(test$chisq,length(groups)-1,lower.tail=FALSE)
  if(!is.null(expected_p)) stopifnot(abs(pvalue-expected_p)<1e-10)
  ticks <- seq(0,max(d$time),by=50)
  if(length(ticks)<3) ticks <- pretty(c(0,max(d$time)),n=5)
  ticks <- ticks[ticks>=0 & ticks<=max(d$time)]
  xmax <- max(d$time)
  legend_labels <- paste("Cluster",groups)
  plot_groups <- factor(d$cluster,levels=groups,labels=legend_labels)
  plot <- MOSD::plot.KM(survival::Surv(d$time,d$event),plot_groups,
    color=unname(colors),risk.table=FALSE,xlab="Follow up (months)",ylab=endpoint,title=NULL)
  for(i in seq_along(groups)) {
    observed <- plot$data[as.character(plot$data$strata)==legend_labels[i],]
    expected <- curve[curve$cluster==as.character(groups[i]),]
    stopifnot(nrow(observed)==nrow(expected),
      isTRUE(all.equal(observed$time,expected$time,tolerance=1e-12)),
      isTRUE(all.equal(observed$surv,expected$probability,tolerance=1e-12)))
  }
  plot$layers <- Filter(function(layer)!inherits(layer$geom,"GeomText"),plot$layers)
  for(i in seq_along(plot$layers)) {
    if(inherits(plot$layers[[i]]$geom,"GeomStep")) plot$layers[[i]]$aes_params$linewidth <- .8
    if(inherits(plot$layers[[i]]$geom,"GeomPoint")) {
      plot$layers[[i]]$aes_params$shape <- "+"
      plot$layers[[i]]$aes_params$size <- 4
      plot$layers[[i]]$aes_params$stroke <- .7
    }
  }
  plot$scales$scales <- Filter(function(scale)!any(scale$aesthetics %in% c("x","y")),plot$scales$scales)
  plot <- plot+scale_x_continuous(breaks=ticks)+
    scale_y_continuous(breaks=seq(0,1,.25),labels=scales::label_percent(accuracy=1))+
    coord_cartesian(xlim=c(-.045*xmax,1.045*xmax),ylim=c(0,1.03),expand=FALSE)+
    labs(x=NULL,colour=NULL,linetype=NULL,shape=NULL,title=NULL,y=endpoint)+theme_brca+
    theme(legend.position="top",legend.direction="horizontal",legend.text=element_text(size=fonts$survival$legend_text_pt),
          panel.border=element_blank(),axis.line=element_line(colour="black",linewidth=.5),
          legend.key.height=grid::unit(4.4,"mm"),legend.key.width=grid::unit(6,"mm"),
          legend.spacing.x=grid::unit(1,"mm"),legend.box.spacing=grid::unit(1,"mm"),
          legend.margin=margin(0,0,0,0),legend.background=element_blank())+
    annotate("text",x=0,y=.055,label=sprintf("Global log-rank p = %.3g",pvalue),
             hjust=0,size=fonts$survival$p_text_mm,family=fonts$family,colour="#222222")
  risk <- expand.grid(time=ticks,cluster=as.character(groups),stringsAsFactors=FALSE)
  risk$at_risk <- vapply(seq_len(nrow(risk)),function(i)
    sum(d$cluster==as.integer(risk$cluster[i]) & d$time>=risk$time[i]),integer(1))
  risk$cluster <- factor(risk$cluster,levels=rev(as.character(groups)))
  risk_data <- data.frame(time=d$time,event=d$event,group=plot_groups)
  risk_fit <- survival::survfit(survival::Surv(time,event)~group,data=risk_data)
  rp <- survminer::ggsurvplot(risk_fit,data=risk_data,risk.table=TRUE,
    risk.table.y.text=FALSE,risk.table.title="",palette=unname(colors),legend.labs=legend_labels,
    break.time.by=50,fontsize=fonts$survival$risk_text_mm,ggtheme=theme_brca)$table

  rp$data <- rp$data[rp$data$time<=xmax,,drop=FALSE]
  for(i in seq_along(rp$layers)) if(is.data.frame(rp$layers[[i]]$data) && "time" %in% names(rp$layers[[i]]$data)) {
    rp$layers[[i]]$data <- rp$layers[[i]]$data[rp$layers[[i]]$data$time<=xmax,,drop=FALSE]
    stopifnot(all(rp$layers[[i]]$data$time %in% ticks))
  }
  stopifnot(nrow(rp$data)>0,all(rp$data$time %in% ticks))
  direct_risk <- vapply(seq_len(nrow(rp$data)),function(i) {
    group <- groups[match(as.character(rp$data$strata[i]),legend_labels)]
    sum(d$cluster==group & d$time>=rp$data$time[i])
  },integer(1))
  stopifnot(identical(as.integer(rp$data$n.risk),direct_risk))
  rp$scales$scales <- Filter(function(scale)!("x" %in% scale$aesthetics),rp$scales$scales)
  rp <- rp+scale_x_continuous(breaks=ticks,expand=expansion(mult=0))+
    coord_cartesian(xlim=c(-.045*xmax,1.045*xmax),expand=TRUE)+
    labs(x="Follow up (months)",y=NULL,title=NULL)+
    theme(axis.title.x=element_text(size=fonts$axis_title_pt),axis.text.x=element_text(size=fonts$axis_text_pt),
      legend.position="none",plot.margin=margin(0,8,2,6))
  full <- cowplot::plot_grid(plot,rp,ncol=1,align="v",axis="lr",rel_heights=c(1,fonts$survival$risk_panel_ratio))
  save_pdf(full,path,fonts$pages$survival$width_mm,fonts$pages$survival$height_mm)
  stem <- basename(sub("\\.pdf$","",path))
  write.csv(curve,file.path(qa,paste0(stem,"_KM_steps.csv")),row.names=FALSE)
  write.csv(censor,file.path(qa,paste0(stem,"_censor_marks.csv")),row.names=FALSE)
  write.csv(risk,file.path(qa,paste0(stem,"_risk_counts.csv")),row.names=FALSE)
  jsonlite::write_json(list(samples=nrow(d),events=sum(d$event),global_logrank_p=pvalue,
    populated_clusters=groups,cluster_counts=as.list(table(d$cluster)),palette=as.list(colors)),
    file.path(qa,paste0(stem,"_numerical_validation.json")),auto_unbox=TRUE,pretty=TRUE,digits=NA)
}

source("src/brca_crc_reference_layout.R")
contingency_plot <- crc_reference_contingency

sankey_plot <- function(tab,path) {
  stopifnot(sum(tab)>0)
  blocks <- function(totals) {
    gap <- .018;h <- totals/sum(totals)*(1-gap*(length(totals)-1))
    bottom <- c(0,head(cumsum(h+gap),-1));data.frame(bottom=bottom,top=bottom+h)
  }
  left <- blocks(rowSums(tab));right <- blocks(colSums(tab))
  lc <- left$bottom;rc <- right$bottom;flows <- list();number <- 0
  x <- seq(.18,.82,length.out=160);t <- (x-min(x))/diff(range(x));smooth <- t*t*(3-2*t)
  for(i in seq_len(nrow(tab))) for(j in seq_len(ncol(tab))) {
    if(tab[i,j]==0) next
    lh <- tab[i,j]/sum(tab)*(1-.018*(nrow(tab)-1));rh <- tab[i,j]/sum(tab)*(1-.018*(ncol(tab)-1))
    number <- number+1
    flows[[number]] <- data.frame(x=x,low=(1-smooth)*lc[i]+smooth*rc[j],
       high=(1-smooth)*(lc[i]+lh)+smooth*(rc[j]+rh),cluster=rownames(tab)[i],id=number)
    lc[i] <- lc[i]+lh;rc[j] <- rc[j]+rh
  }
  left$cluster <- rownames(tab);right$pam50 <- colnames(tab)
  p <- ggplot()+geom_ribbon(data=do.call(rbind,flows),aes(x=x,ymin=low,ymax=high,group=id,fill=cluster),alpha=.42)+
    scale_fill_manual(values=palette,guide="none")+
    geom_rect(data=left,aes(xmin=.12,xmax=.18,ymin=bottom,ymax=top),fill=unname(palette[left$cluster]))+
    geom_rect(data=right,aes(xmin=.82,xmax=.88,ymin=bottom,ymax=top),fill=unname(pam_colors[right$pam50]))+
    coord_cartesian(xlim=c(0,1),ylim=c(-.02,1.02),expand=FALSE,clip="off")+
    theme_void(base_family=fonts$family)+theme(legend.position="none",plot.margin=margin(0,0,0,0))
  dimensions <- fonts$pages$sankey
  drawing <- function() {
    grid::grid.newpage()
    x0<-3;y0<-3;w<-dimensions$width_mm-6;h<-dimensions$height_mm-26
    grid::pushViewport(grid::viewport(x=grid::unit(x0,"mm"),y=grid::unit(y0,"mm"),
      width=grid::unit(w,"mm"),height=grid::unit(h,"mm"),just=c("left","bottom")))
    grid::grid.draw(ggplotGrob(p));grid::popViewport()
    for(i in seq_len(nrow(left))) grid::grid.text(paste("Cluster",left$cluster[i]),
      x=grid::unit(x0+w*.11,"mm"),y=grid::unit(y0+h*((left$bottom[i]+left$top[i])/2+.02)/1.04,"mm"),
      just="right",gp=grid::gpar(fontsize=fonts$sankey$cluster_label_pt,fontfamily=fonts$family))
    for(i in seq_len(nrow(right))) grid::grid.text(right$pam50[i],
      x=grid::unit(x0+w*.89,"mm"),y=grid::unit(y0+h*((right$bottom[i]+right$top[i])/2+.02)/1.04,"mm"),
      just="left",gp=grid::gpar(fontsize=fonts$sankey$reference_label_pt,fontfamily=fonts$family))
  }
  save_pdf(drawing,path,dimensions$width_mm,dimensions$height_mm,draw=TRUE)
}

draw_umap <- crc_reference_umap

if(task=="umap") {
  cohort <- argument("cohort","BRCA")
  stopifnot(cohort %in% c("BRCA","CRC"))
  draw_umap(argument("points-dir",file.path(cohort,"results/umap")),
    argument("output",file.path(cohort,"figures/umap_integrated.pdf")),cohort)
} else if(task %in% c("core","survival")) {
  if(task=="core") {
  predictions <- read_table(file.path(results,"predictions.csv"))
  coordinates <- read_table(argument("coordinates"),row.names=1)
  ids <- match(predictions$sample_id,rownames(coordinates));stopifnot(!anyNA(ids))
  plot_data <- data.frame(coordinates[ids,,drop=FALSE],cluster=factor(predictions$cluster,levels=1:5))
  p <- ggplot(plot_data,aes(DC1,DC2,fill=cluster))+geom_point(shape=21,size=2,stroke=.15,colour="white")+
    scale_fill_manual(values=palette,name=NULL,labels=paste("Cluster",1:5))+labs(x="DC 1",y="DC 2")+
    theme_brca+theme(legend.position="bottom")
  save_pdf(p,file.path(figures,"unified_dm_embedding.pdf"),165,145)
  }
  s <- read_table(file.path(results,"survival_analysis_table.csv"))
  summary <- jsonlite::read_json(file.path(results,"survival_summary.json"),simplifyVector=TRUE)
  km_plot(s,file.path(figures,"kaplan_meier.pdf"),"time","event","cluster",summary$global_logrank_p)
  if(task=="core" && file.exists(file.path(results,"umap/plot_points.csv")))
    draw_umap(file.path(results,"umap"),file.path(figures,"umap_integrated.pdf"))
} else if(task=="pam50") {
  folder <- file.path(results,"pam50");out <- file.path(figures,"pam50")
  tab <- as.matrix(read_table(file.path(folder,"cluster_pam50_contingency.csv"),row.names=1));storage.mode(tab)<-"double"
  contingency_plot(tab,file.path(out,"cluster_pam50_heatmap.pdf"))
  sankey_plot(tab,file.path(out,"cluster_pam50_sankey.pdf"))
} else if(task=="external") {
  folder <- file.path(results,"external_validation");out <- file.path(figures,"external_validation")
  tab <- as.matrix(read_table(file.path(folder,"predicted_cluster_pam50_contingency.csv"),row.names=1));storage.mode(tab)<-"double"
  contingency_plot(tab,file.path(out,"metabric_cluster_pam50_heatmap.pdf"))
  summary <- jsonlite::read_json(file.path(folder,"summary.json"),simplifyVector=TRUE)
  if(!is.null(summary$global_logrank_p)) {
    d <- read_table(file.path(folder,"metabric_dfs_table.csv"))
    km_plot(d,file.path(out,"metabric_dfs_kaplan_meier.pdf"),"dfs_month","dfs_event","predicted_cluster",
      summary$global_logrank_p,"Disease-free survival (%)")
  }
} else if(task=="classifiers") {
  cohort <- argument("cohort","BRCA")
  stopifnot(cohort %in% c("BRCA","CRC"))
  current <- jsonlite::read_json(file.path(cohort,"config/default.json"),simplifyVector=TRUE)
  d <- read_table(file.path(results,"classifiers/classifier_metrics.csv"))
  crc_reference_classifiers(d,file.path(figures,"classifiers/classifier_metrics.pdf"),cohort,current$clusters)
} else if(task=="mutation") {
  matrix <- as.matrix(read_table(file.path(results,"mutation/oncoprint_matrix.csv"),row.names=1,
                                na.strings=character(),colClasses="character"))
  ann <- read_table(file.path(results,"mutation/oncoprint_annotations.csv"),row.names=1)
  ann <- ann[match(colnames(matrix),rownames(ann)),,drop=FALSE]
  stopifnot(ncol(matrix)==628,!anyNA(matrix),identical(rownames(ann),colnames(matrix)))
  binary <- ifelse(matrix=="",0L,1L);dimnames(binary)<-dimnames(matrix)
  pam <- as.character(ann$pam50);pam[is.na(pam)|!pam %in% names(pam_colors)] <- "Unknown"
  top <- ComplexHeatmap::HeatmapAnnotation(
    Cluster=factor(ann$cluster,levels=1:5),PAM50=pam,
    col=list(Cluster=palette,PAM50=pam_colors),show_annotation_name=TRUE,
    annotation_name_gp=grid::gpar(fontsize=fonts$mutation$heading_pt,fontfamily=fonts$family),
    annotation_legend_param=list(Cluster=list(labels=paste("Cluster",1:5),
      title_gp=grid::gpar(fontsize=fonts$mutation$heading_pt,fontfamily=fonts$family),
      labels_gp=grid::gpar(fontsize=fonts$mutation$body_pt,fontfamily=fonts$family)),
      PAM50=list(title_gp=grid::gpar(fontsize=fonts$mutation$heading_pt,fontfamily=fonts$family),
        labels_gp=grid::gpar(fontsize=fonts$mutation$body_pt,fontfamily=fonts$family))),
    simple_anno_size=grid::unit(4,"mm"))
  right <- ComplexHeatmap::rowAnnotation(Patients=ComplexHeatmap::anno_barplot(rowSums(binary),
    gp=grid::gpar(fill="#214E82",col=NA),border=FALSE,width=grid::unit(18,"mm"),
    axis_param=list(gp=grid::gpar(fontsize=fonts$mutation$body_pt,fontfamily=fonts$family))))
  heatmap <- ComplexHeatmap::Heatmap(binary,name="Mutation recorded",col=c("0"="#F4F4F4","1"="#214E82"),
    cluster_rows=FALSE,cluster_columns=FALSE,show_column_names=FALSE,top_annotation=top,
    right_annotation=right,column_split=factor(ann$cluster,levels=1:5),column_title=NULL,
    column_gap=grid::unit(.6,"mm"),row_names_side="left",
    row_names_gp=grid::gpar(fontsize=fonts$mutation$body_pt,fontfamily=fonts$family),
    width=grid::unit(155,"mm"),height=grid::unit(42,"mm"),
    rect_gp=grid::gpar(col=NA),heatmap_legend_param=list(at=c(0,1),
      labels=c("No mutation recorded","Mutation recorded"),
      title_gp=grid::gpar(fontsize=fonts$mutation$heading_pt,fontfamily=fonts$family),
      labels_gp=grid::gpar(fontsize=fonts$mutation$body_pt,fontfamily=fonts$family)))
  drawing <- function() ComplexHeatmap::draw(heatmap,merge_legends=TRUE,
    heatmap_legend_side="right",annotation_legend_side="right",
    padding=grid::unit(c(4,4,4,4),"mm"))
  save_pdf(drawing,file.path(figures,"mutation/brca_oncoprint.pdf"),265,110,draw=TRUE)
} else if(task=="pathways") {
  scores <- as.matrix(read_table(file.path(results,"functional_heatmaps/functional_heatmap_matrix.csv"),row.names=1))
  storage.mode(scores) <- "double"
  stopifnot(identical(colnames(scores),paste0("Cluster",1:5)),all(is.finite(scores)|is.na(scores)))
  statements <- as.list(parse("src/functional_heatmaps.R"))
  statement <- Filter(function(e) is.call(e)&&identical(e[[1]],as.name("<-"))&&
    identical(e[[2]],as.name("pathway_groups")),statements)
  stopifnot(length(statement)==1);eval(statement[[1]])
  display <- scores;display[] <- pmax(-2,pmin(2,scores))

  stopifnot(identical(is.na(display),is.na(scores)))
  score_color <- circlize::colorRamp2(c(-2,0,2),c("#92C5DE","#FFFFFF","#F4A582"))
  rows <- vapply(pathway_groups,function(group)sum(unname(group)%in%rownames(scores)),integer(1))
  heights <- rows*5.5+15.5
  heatmaps <- lapply(names(pathway_groups),function(group) {
    requested <- pathway_groups[[group]];requested<-requested[unname(requested)%in%rownames(scores)]
    stopifnot(length(requested)>0)
    mat <- display[unname(requested),,drop=FALSE];rownames(mat)<-names(requested);colnames(mat)<-paste0("C",1:5)
    annotation <- ComplexHeatmap::HeatmapAnnotation(Cluster=factor(1:5,levels=1:5),
      col=list(Cluster=palette),show_annotation_name=FALSE,show_legend=FALSE,simple_anno_size=grid::unit(3,"mm"))
    ComplexHeatmap::Heatmap(mat,name="Score",col=score_color,cluster_rows=FALSE,cluster_columns=FALSE,
      rect_gp=grid::gpar(col="white",lwd=.5),row_names_side="left",
      row_names_gp=grid::gpar(fontsize=fonts$pathways$body_pt,fontfamily=fonts$family),
      column_names_gp=grid::gpar(fontsize=fonts$pathways$body_pt,fontfamily=fonts$family),
      column_names_rot=0,column_title=NULL,top_annotation=annotation,width=grid::unit(27.5,"mm"),
      height=grid::unit(nrow(mat)*5.5,"mm"),show_heatmap_legend=FALSE,na_col="#E5E5E5")
  })
  drawing <- function() {
    grid::grid.newpage();xs<-c(36,108,36,108,36);tops<-numeric(5)
    for(indices in list(c(1,3,5),c(2,4)))
      tops[indices] <- 12+c(0,head(cumsum(heights[indices]+3),-1))
    for(i in seq_along(heatmaps)) {
      grid::pushViewport(grid::viewport(x=grid::unit(xs[i],"mm"),
        y=grid::unit(1,"npc")-grid::unit(tops[i]+heights[i]/2,"mm"),
        width=grid::unit(70,"mm"),height=grid::unit(heights[i],"mm")))
      ComplexHeatmap::draw(heatmaps[[i]],newpage=FALSE,padding=grid::unit(rep(1,4),"mm"))
      grid::popViewport()
    }
    score_legend <- ComplexHeatmap::Legend(title="Signed -log10(P)",col_fun=score_color,
      at=c(-2,-1,0,1,2),legend_height=grid::unit(28,"mm"),
      title_gp=grid::gpar(fontsize=fonts$pathways$heading_pt,fontfamily=fonts$family),
      labels_gp=grid::gpar(fontsize=fonts$pathways$body_pt,fontfamily=fonts$family))
    cluster_legend <- ComplexHeatmap::Legend(title="IMGF cluster",labels=paste("Cluster",1:5),
      legend_gp=grid::gpar(fill=unname(palette)),title_gp=grid::gpar(fontsize=fonts$pathways$heading_pt,fontfamily=fonts$family),
      labels_gp=grid::gpar(fontsize=fonts$pathways$body_pt,fontfamily=fonts$family))
    requested_ids <- unique(unname(unlist(pathway_groups)))
    plotted <- display[intersect(requested_ids,rownames(display)),,drop=FALSE]
    if(anyNA(plotted)) {
      missing <- ComplexHeatmap::Legend(labels="Missing",legend_gp=grid::gpar(fill="#E5E5E5"),
        labels_gp=grid::gpar(fontsize=fonts$pathways$body_pt,fontfamily=fonts$family))
      cluster_legend <- ComplexHeatmap::packLegend(cluster_legend,missing,direction="vertical",gap=grid::unit(2,"mm"))
    }
    legends <- ComplexHeatmap::packLegend(score_legend,cluster_legend,direction="horizontal",gap=grid::unit(6,"mm"))
    ComplexHeatmap::draw(legends,x=grid::unit(108,"mm"),
      y=grid::unit(1,"npc")-grid::unit(tops[4]+heights[4]+3,"mm"),just=c("center","top"))
  }
  save_pdf(drawing,file.path(figures,"functional_pathway_heatmaps_k5.pdf"),144,190,draw=TRUE)
  write.csv(display,file.path(qa,"functional_heatmap_display_matrix.csv"))
} else stop("Unknown BRCA figure task")
