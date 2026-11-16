crc_reference_contingency <- function(tab,path) {
  hm <- expand.grid(row=rownames(tab),column=colnames(tab),stringsAsFactors=FALSE)
  hm$count <- as.vector(tab)
  hm$row <- factor(hm$row,levels=rev(rownames(tab)))
  hm$column <- factor(hm$column,levels=colnames(tab))
  hm$text_colour <- ifelse(hm$count>max(hm$count)*.55,"white","black")
  plot <- ggplot(hm,aes(column,row,fill=count))+geom_tile()+
    geom_text(aes(label=count,colour=text_colour),size=5,family="Arial")+
    scale_colour_identity()+
    scale_fill_gradientn(colours=c("#f7fbff","#deebf7","#c6dbef","#9ecae1","#6baed6","#4292c6","#2171b5","#08519c","#08306b"))+
    scale_y_discrete(labels=paste("Cluster",rev(rownames(tab))))+
    labs(x="PAM50 subtype",y="Current BRCA IMGF cluster",fill="Patients",title=NULL)+
    theme_brca+theme(axis.text.x=element_text(angle=30,hjust=1,size=13),axis.text.y=element_text(size=13,colour="black"),
      axis.ticks=element_blank(),axis.line=element_blank(),legend.title=element_text(size=13),
      legend.text=element_text(size=12),legend.key.height=grid::unit(9,"mm"),plot.title=element_blank())
  save_pdf(plot,path,fonts$pages$contingency$width_mm,fonts$pages$contingency$height_mm)
}

crc_reference_umap <- function(folder,path,cohort="BRCA") {
  points <- read_table(file.path(folder,"plot_points.csv"));edges <- read_table(file.path(folder,"display_edges.csv"))
  current <- read_table(file.path(cohort,"results/predictions.csv"));colors <- cohort_palette(cohort)
  groups <- seq_along(colors);idx <- match(points$sample_id,current$sample_id)
  stopifnot(nrow(points)==nrow(current),!anyDuplicated(points$sample_id),!anyNA(idx),
    all(points$cluster==current$cluster[idx]),all(points$cluster %in% groups),
    all(is.finite(points$UMAP1)),all(is.finite(points$UMAP2)))
  si<-match(edges$source,points$sample_id);ti<-match(edges$target,points$sample_id)
  stopifnot(!anyNA(si),!anyNA(ti))
  segments<-data.frame(x=points$UMAP1[si],y=points$UMAP2[si],xend=points$UMAP1[ti],yend=points$UMAP2[ti])
  levels<-c("common","unique:mRNA","unique:Methylation","unique:miRNA")
  stopifnot(all(points$membership %in% levels))
  shapes<-setNames(c(21,22,24,23),levels)
  points$cluster<-factor(points$cluster,levels=groups);points$membership<-factor(points$membership,levels=levels)
  common<-points[points$membership=="common",];unique<-points[points$membership!="common",]
  plot<-ggplot()+geom_segment(data=segments,aes(x,y,xend=xend,yend=yend),colour="#b9bec4",alpha=.12,linewidth=.08)+
    geom_point(data=common,aes(UMAP1,UMAP2,fill=cluster,shape=membership),size=1.4,stroke=0,alpha=.82)+
    geom_point(data=unique,aes(UMAP1,UMAP2,fill=cluster,shape=membership),size=2.1,stroke=.3,alpha=.98,colour="#171717")+
    scale_fill_manual(values=colors)+scale_shape_manual(values=shapes)+
    scale_x_continuous(expand=expansion(mult=.05))+scale_y_continuous(expand=expansion(mult=.05))+
    theme_void(base_family="Arial")+theme(legend.position="none",plot.margin=margin(0,0,0,0),
      panel.border=element_rect(fill=NA,colour="#9a9a9a",linewidth=.3))
  dimensions <- unlist(fonts$pages$umap[c("width_mm","height_mm")])
  view_w<-dimensions[1]*.665;view_h<-view_w/1.10
  lx<-10+view_w;tw<-dimensions[1]-lx-1
  fit_font<-function(label,maximum,width,minimum=8.5) {
    value<-maximum
    while(value>minimum) {
      size<-grid::convertWidth(grid::grobWidth(grid::textGrob(label,
        gp=grid::gpar(fontsize=value,fontfamily="Arial"))),"mm",valueOnly=TRUE)
      if(size<=width) break
      value<-value-.25
    }
    value
  }
  labels<-c("Common to all\nmodalities","Unique to mRNA","Unique to Methylation","Unique to miRNA")
  heading_pt<-fit_font("Sample membership",12,tw)
  body_pt<-fit_font(labels,10.5,tw-4)
  drawing<-function() {
    grid::grid.newpage()
    grid::pushViewport(grid::viewport(x=grid::unit(7,"mm"),y=grid::unit(9,"mm"),
      width=grid::unit(view_w,"mm"),height=grid::unit(view_h,"mm"),just=c("left","bottom")))
    grid::grid.draw(ggplotGrob(plot));grid::popViewport()
    grid::grid.text("UMAP 1",x=grid::unit(7+view_w/2,"mm"),y=grid::unit(4,"mm"),
      gp=grid::gpar(fontsize=12,fontfamily="Arial"))
    grid::grid.text("UMAP 2",x=grid::unit(2,"mm"),y=grid::unit(9+view_h/2,"mm"),rot=90,
      gp=grid::gpar(fontsize=12,fontfamily="Arial"))
    grid::grid.text("Sample membership",x=grid::unit(lx,"mm"),y=grid::unit(dimensions[2]-14,"mm"),just="left",
      gp=grid::gpar(fontsize=heading_pt,fontfamily="Arial",fontface="bold"))
    for(i in 1:4) {
      y<-dimensions[2]-22-c(0,9,15,21)[i]
      grid::grid.points(x=grid::unit(lx+1.5,"mm"),y=grid::unit(y,"mm"),pch=shapes[i],
        size=grid::unit(2.8,"mm"),gp=grid::gpar(fill="#c9c9c9",col="#171717",lwd=.6))
      grid::grid.text(labels[i],x=grid::unit(lx+5,"mm"),y=grid::unit(y,"mm"),just="left",
        gp=grid::gpar(fontsize=body_pt,fontfamily="Arial"))
    }

    grid::grid.text("IMGF cluster",x=grid::unit(lx,"mm"),y=grid::unit(35,"mm"),just="left",
      gp=grid::gpar(fontsize=12,fontfamily="Arial",fontface="bold"))
    for(i in groups) {
      y<-25-(i-1)*5
      grid::grid.points(x=grid::unit(lx+1.5,"mm"),y=grid::unit(y,"mm"),pch=16,
        size=grid::unit(2.5,"mm"),gp=grid::gpar(col=colors[i]))
      grid::grid.text(paste("Cluster",i),x=grid::unit(lx+5,"mm"),y=grid::unit(y,"mm"),just="left",
        gp=grid::gpar(fontsize=10.5,fontfamily="Arial"))
    }
  }
  save_pdf(drawing,path,dimensions[1],dimensions[2],draw=TRUE,class_colours=colors)
  stem<-basename(sub("\\.pdf$","",path))
  jsonlite::write_json(list(cohort=cohort,reference="original CRC right-hand-legend layout",
    patients=nrow(points),edges=nrow(edges),coordinates_recomputed=FALSE,
    plot_rectangle_mm=c(7,9,view_w,view_h),membership_heading_mm=c(lx,dimensions[2]-14),
    membership_label_x_mm=lx+5,membership_heading_pt=heading_pt,membership_body_pt=body_pt,
    class_heading_mm=c(lx,35),class_row_y_mm=25-(groups-1)*5,
    points_md5=unname(tools::md5sum(file.path(folder,"plot_points.csv"))),
    edges_md5=unname(tools::md5sum(file.path(folder,"display_edges.csv")))),
    file.path(qa,paste0(stem,"_layout.json")),pretty=TRUE,auto_unbox=TRUE,digits=NA)
}

crc_reference_classifiers <- function(d,path,cohort="BRCA",k=5) {
  stopifnot(nrow(d)==35,!anyNA(d))
  style<-fonts$classifiers
  stopifnot(cohort %in% c("BRCA","CRC"),!is.null(style),
    !anyDuplicated(d[c("classifier","combination")]),
    all(as.matrix(d[c("accuracy","macro_f1","weighted_f1")])>=0),
    all(as.matrix(d[c("accuracy","macro_f1","weighted_f1")])<=1))
  d$classifier<-factor(d$classifier,levels=c("RF","SVM","XGBoost","MLP","KNN"))
  combinations<-unique(d$combination);d$combination<-factor(d$combination,levels=combinations)
  colors<-setNames(c("#1f77b4","#ff7f0e","#2ca02c","#9467bd","#8c564b","#e377c2","#bcbd22"),combinations)
  measures<-c(accuracy="Accuracy",macro_f1="Macro-F1",weighted_f1="Weighted-F1")
  plots<-lapply(seq_along(measures),function(i) {
    values<-data.frame(d,value=d[[names(measures)[i]]])
    p<-ggplot(values,aes(classifier,value,fill=combination))+geom_col(position=position_dodge(.8),width=.8)+
      scale_fill_manual(values=colors,name=NULL)+scale_y_continuous(limits=c(0,1),breaks=seq(0,1,.2),expand=c(0,0))+
      labs(x=NULL,y=unname(measures[i]))+theme_classic(base_size=style$base_pt,base_family=fonts$family)+
      theme(axis.text=element_text(size=style$axis_text_pt,colour="black"),
        axis.title=element_text(size=style$axis_title_pt),
        axis.line=element_line(linewidth=.35),axis.ticks=element_line(linewidth=.35),
        panel.grid.major.y=element_line(colour="#E5E5E5",linewidth=.3),
        plot.margin=margin(6,9,6,9),legend.position="top",
        legend.direction="horizontal",legend.background=element_blank(),
        legend.key.height=grid::unit(4,"mm"),legend.key.width=grid::unit(5,"mm"),
        legend.text=element_text(size=style$legend_text_pt),legend.margin=margin(3,0,3,0))+
      guides(fill=guide_legend(ncol=style$legend_columns,byrow=FALSE))
    p
  })
  full<-patchwork::wrap_plots(plots,ncol=1,guides="collect")+
    patchwork::plot_annotation(
      title=sprintf("%s current IMGF K=%d labels: classifier comparison",cohort,as.integer(k)),
      theme=theme(plot.title=element_text(size=style$title_pt,hjust=.5,family=fonts$family),
                  plot.margin=margin(8,6,5,6))) & theme(legend.position="top")
  save_pdf(full,path,fonts$pages$classifiers$width_mm,fonts$pages$classifiers$height_mm)
}
