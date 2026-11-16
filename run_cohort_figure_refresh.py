"""Refresh BRCA figures against the archived CRC layout."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
RSCRIPT="D:/Mysoftware/R/R-4.3.1/bin/Rscript.exe"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_reference():
    protected=read(ROOT/"analysis/brca_match_original_crc_20261111/protected.json")
    reference={p:h for p,h in protected.items() if p.startswith("CRC/figures/") or
        (p.startswith("figures/final_collection_20261023/") and "_CRC_" in p)}
    bad=[p for p,h in reference.items() if sha(ROOT/p)!=h]
    if bad: raise RuntimeError("The preserved original CRC figure reference changed: "+str(bad))

def synchronize():
    mapping={
        "kaplan_meier.pdf":"BRCA/figures/kaplan_meier.pdf",
        "brca_integrated_umap.pdf":"BRCA/figures/umap_integrated.pdf",
        "cluster_pam50_heatmap.pdf":"BRCA/figures/downstream/pam50/cluster_pam50_heatmap.pdf",
        "cluster_pam50_sankey.pdf":"BRCA/figures/downstream/pam50/cluster_pam50_sankey.pdf",
        "functional_pathway_heatmaps_k5.pdf":"BRCA/figures/functional_pathway_heatmaps_k5.pdf",
        "classifier_metrics.pdf":"BRCA/figures/downstream/classifiers/classifier_metrics.pdf",
        "metabric_cluster_pam50_heatmap.pdf":"BRCA/figures/downstream/external_validation/metabric_cluster_pam50_heatmap.pdf",
        "metabric_dfs_kaplan_meier.pdf":"BRCA/figures/downstream/external_validation/metabric_dfs_kaplan_meier.pdf",
    }
    delivery=ROOT/"BRCA/figures/BRCA"
    for name,source in mapping.items():
        if (delivery/name).exists(): shutil.copy2(ROOT/source,delivery/name)
    sys.path.insert(0,str(ROOT/"src"))
    from sync_brca_formal_collection import sync_brca_collection
    result=sync_brca_collection()
    manifest_path=ROOT/"experiments/figure_collection_20261023/collection_manifest.json"
    manifest=read(manifest_path)
    manifest["BRCA_layout_reference"]={"reference":"original CRC PDFs, unchanged",
        "renderer":"src/brca_formal_plot.R","UMAP_legends":"right-hand membership above cluster"}
    manifest.setdefault("figures",{})["10_CRC_UMAP_overlap07_K4.pdf"]={
        "source":"analysis/brca_match_original_crc_20261111/CRC_original_reference/10_CRC_UMAP_overlap07_K4.pdf",
        "sha256":sha(ROOT/"figures/final_collection_20261023/10_CRC_UMAP_overlap07_K4.pdf"),
        "action":"restored_original_CRC_right_legend_reference"}
    manifest.pop("shared_cohort_figure_layout",None)
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print("BRCA PDFs synchronized; CRC reference PDFs unchanged.",flush=True)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort",choices=["BRCA","CRC","all"],default="BRCA")
    parser.add_argument("--types",default="core,reference,pathways,classifiers,external")
    parser.add_argument("--sync-only",action="store_true")
    args=parser.parse_args()
    types=args.types.split(",")
    if not set(types).issubset({"core","survival","umap","reference","pam50","pathways","classifiers","external"}):
        parser.error("Unknown figure type")
    verify_reference()
    if args.cohort=="CRC":
        print("CRC is the preserved original format reference; no CRC figure is redrawn.")
        return
    if not args.sync_only:
        for kind in types:
            task="pam50" if kind=="reference" else kind
            results="BRCA/results" if task in ("core","survival","umap","pathways") else "BRCA/results/downstream"
            figures="BRCA/figures" if task in ("core","survival","umap","pathways") else "BRCA/figures/downstream"
            command=[RSCRIPT,"--vanilla","src/brca_formal_plot.R","--task",task,
                "--results-dir",results,"--figures-dir",figures]
            if task=="core": command += ["--coordinates","BRCA/results/imgf/dm_embedding.csv"]
            log=ROOT/"BRCA/logs"/("original_CRC_format_"+task+".log")
            print("[BRCA] Drawing saved "+task+" results in original CRC format",flush=True)
            with log.open("w",encoding="utf-8") as output:
                completed=subprocess.run(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
            if completed.returncode: raise RuntimeError(log.read_text(encoding="utf-8")[-4000:])
    synchronize()
    verify_reference()

if __name__=="__main__":main()
