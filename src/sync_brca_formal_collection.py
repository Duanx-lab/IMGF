"""Keep the established collected BRCA PDFs aligned with the formal group."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def sync_brca_collection():
    config=json.loads((ROOT/"BRCA/config/default.json").read_text(encoding="utf-8"))
    downstream=json.loads((ROOT/"BRCA/config/downstream.json").read_text(encoding="utf-8"))
    ratio=float(config["overlap_ratio"]);k=int(config["clusters"])

    if ratio!=0.6 or k!=5: return {"copied":[],"reason":"Not the promoted fixed group"}
    archive=ROOT/"BRCA/overlap_0.5/formal_archive_20261110"
    if not (archive/"archive_manifest.json").exists():
        raise RuntimeError("The previous formal BRCA group must be archived first")
    out=ROOT/"figures/final_collection_20261023";out.mkdir(parents=True,exist_ok=True)
    retired=archive/"retired_delivery_files"
    for old in ("03_BRCA_survival_overlap05_K5.pdf","04_BRCA_UMAP_overlap05_K5.pdf","07_BRCA_mutation_user_provided.pdf"):
        source=out/old
        if source.exists():
            retired.mkdir(parents=True,exist_ok=True)
            target=retired/old;counter=1
            while target.exists():
                target=retired/f"{source.stem}_{counter}.pdf";counter+=1
            shutil.move(str(source),str(target))
    model=downstream["external_validation"]["classifier"]
    current_external=f"15_BRCA_METABRIC_DFS_{model}.pdf"
    for source in sorted(out.glob("15_BRCA_METABRIC_DFS_*.pdf")):
        if source.name==current_external:
            continue
        retired_external=ROOT/"BRCA/formal_history/retired_external_figures"
        retired_external.mkdir(parents=True,exist_ok=True)
        target=retired_external/source.name;counter=1
        while target.exists():
            target=retired_external/f"{source.stem}_{counter}.pdf";counter+=1
        shutil.move(str(source),str(target))
    mapping={
        "03_BRCA_survival_overlap06_K5.pdf":"BRCA/figures/kaplan_meier.pdf",
        "04_BRCA_UMAP_overlap06_K5.pdf":"BRCA/figures/umap_integrated.pdf",
        "05_BRCA_PAM50_heatmap.pdf":"BRCA/figures/downstream/pam50/cluster_pam50_heatmap.pdf",
        "06_BRCA_PAM50_sankey.pdf":"BRCA/figures/downstream/pam50/cluster_pam50_sankey.pdf",
        "07_BRCA_mutation_K5.pdf":"BRCA/figures/downstream/mutation/brca_oncoprint.pdf",
        "08_BRCA_functional_pathways_K5.pdf":"BRCA/figures/functional_pathway_heatmaps_k5.pdf",
        f"15_BRCA_METABRIC_DFS_{model}.pdf":"BRCA/figures/downstream/external_validation/metabric_dfs_kaplan_meier.pdf",
    }
    records={}
    for name,relative in mapping.items():
        source=ROOT/relative
        if source.is_file():
            target=out/name;shutil.copy2(source,target)
            digest=hashlib.sha256(target.read_bytes()).hexdigest()
            records[name]={"source":relative,"sha256":digest,"overlap":ratio,"K":k,
                           "class_palette":"config/cohort_cluster_colors.json","action":"current_formal_BRCA"}
    report={"cohort":"BRCA","overlap":ratio,"K":k,"classifier":model,"figures":records}
    (ROOT/"BRCA/reports/formal_figure_delivery.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    manifest_path=ROOT/"experiments/figure_collection_20261023/collection_manifest.json"
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        figures=manifest.setdefault("figures",{})
        for name in list(figures):
            if name in ("03_BRCA_survival_overlap05_K5.pdf","04_BRCA_UMAP_overlap05_K5.pdf","07_BRCA_mutation_user_provided.pdf") or (
                name.startswith("15_BRCA_METABRIC_DFS_") and name!=current_external):
                figures.pop(name)
        figures.update(records)
        manifest["BRCA_formal_group"]={"overlap":ratio,"K":k,"DM":3,
            "classification":"BRCA/results/predictions.csv","palette":"config/cohort_cluster_colors.json",
            "external_classifier":model}
        manifest.setdefault("formal_parameters",{})["BRCA"]={"overlap":ratio,"k":k,"dm":3}
        manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return {"copied":list(records)}

if __name__=="__main__": print(json.dumps(sync_brca_collection()))
