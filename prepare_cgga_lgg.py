"""Prepare the adopted CGGA-LGG cohort from official gene-level arrays."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARRAYS = {"mRNA": "mRNA_array_301", "Methylation": "Methyl_array_159", "miRNA": "microRNA_array_198"}
EVENT = "Censor (alive=0; dead=1)"


def load_archive(source_dir: Path, array: str, kind: str) -> tuple[pd.DataFrame, dict]:
    filename = f"CGGA.{array}_{kind}.20200506.txt.zip"
    path = source_dir / filename
    url = "https://cgga.org.cn/download?" + urllib.parse.urlencode({
        "file": f"download/20200506/{filename}", "time": "20200506", "type": f"{array}_{kind}",
    })
    if not path.is_file():
        request = urllib.request.Request(url, headers={"User-Agent": "IMGF/1.0"})
        temporary = path.with_suffix(".partial")
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        temporary.replace(path)
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith(".txt") and not n.startswith("__MACOSX/")]
        if len(names) != 1:
            raise ValueError(f"Unexpected archive members: {path}")
        frame = pd.read_csv(BytesIO(archive.read(names[0])), sep="\t", encoding="utf-8-sig")
    frame = frame.set_index(frame.columns[0])
    frame.index = frame.index.astype(str).str.strip()
    frame.columns = frame.columns.astype(str).str.strip()
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError(f"Duplicate row or column identifiers: {path}")
    return frame, {"url": url, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "shape": list(frame.shape)}


def eligible_clinical(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    shared = sorted(set.intersection(*(set(frame.index) for frame in frames.values())))
    clinical = frames["mRNA"].loc[shared].copy()
    grades = clinical.Grade.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
    lgg = grades.isin({"II", "III", "2", "3", "GRADEII", "GRADEIII", "WHOII", "WHOIII", "G2", "G3"})
    valid = (pd.to_numeric(clinical.OS, errors="coerce").ge(0)
             & pd.to_numeric(clinical[EVENT], errors="coerce").isin([0, 1])
             & pd.to_numeric(clinical.Age, errors="coerce").notna()
             & clinical.Gender.notna() & clinical.Grade.notna())
    return clinical.loc[lgg & valid].sort_index()


def prepare(source_dir: Path, output: Path) -> None:
    source_dir.mkdir(parents=True, exist_ok=True)
    marker = output / "preparation_audit.json"
    if marker.exists():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if all((output / name).is_file() and hashlib.sha256((output / name).read_bytes()).hexdigest() == sha
               for name, sha in previous["output_sha256"].items()):
            print(f"Reusing verified prepared data: {output}")
            return
        raise ValueError("Prepared files differ from their audit; use a separate output directory.")
    output.mkdir(parents=True, exist_ok=True)
    def acquire(item):
        modality, array = item
        clinical, clinical_source = load_archive(source_dir, array, "clinical")
        matrix, matrix_source = load_archive(source_dir, array, "gene_level")
        return modality, clinical, matrix, {"clinical": clinical_source, "matrix": matrix_source}
    with ThreadPoolExecutor(max_workers=3) as pool:
        acquired = list(pool.map(acquire, ARRAYS.items()))
    clinical = eligible_clinical({name: frame for name, frame, _, _ in acquired})
    if len(clinical) != 86 or int(pd.to_numeric(clinical[EVENT]).sum()) != 42:
        raise ValueError("Official source no longer matches the adopted 86-patient, 42-death cohort.")
    features, sources = [], {}
    for name, _, matrix, provenance in acquired:
        missing = set(clinical.index) - set(matrix.columns)
        if missing:
            raise ValueError(f"{name} is missing matched clinical IDs: {sorted(missing)}")
        frame = matrix.loc[:, clinical.index].T.apply(pd.to_numeric, errors="coerce")
        variance = frame.var(axis=0, ddof=1)
        valid = np.isfinite(frame.to_numpy(dtype=float)).all(axis=0) & variance.gt(0).to_numpy() & np.isfinite(variance.to_numpy())
        ranked = pd.DataFrame({"feature": frame.columns[valid], "variance": variance.loc[frame.columns[valid]].to_numpy()})
        ranked = ranked.sort_values(["variance", "feature"], ascending=[False, True], kind="mergesort").head(2000)
        selected = frame.loc[:, ranked.feature.tolist()]
        selected.index.name = "sample_id"
        selected.to_csv(output / f"{name}.tsv.gz", sep="\t", compression={"method": "gzip", "mtime": 0})
        features.append(ranked.assign(modality=name))
        sources[name] = {**provenance, "selected_shape": list(selected.shape)}
    pd.concat(features, ignore_index=True).to_csv(output / "selected_features.csv", index=False)
    survival = pd.DataFrame({"sample_id": clinical.index, "time": pd.to_numeric(clinical.OS).to_numpy(),
                             "event": pd.to_numeric(clinical[EVENT]).astype(int).to_numpy()})
    survival.to_csv(output / "survival.csv", index=False)
    pd.DataFrame({"sample_id": clinical.index, "reference_label": [None] * len(clinical)}).to_csv(output / "reference_labels.csv", index=False)
    pd.DataFrame([{"cohort": "CGGA_LGG", "samples": 86, "events": 42, "top_features": 2000,
                   "source": "CGGA official 2020-05-06 gene-level arrays"}]).to_csv(output / "preparation_metadata.csv", index=False)
    clinical.to_csv(output / "clinical.csv", index_label="sample_id")
    audit = {"patients": 86, "deaths": 42, "sources": sources,
             "clinical_rule": "Shared WHO II/III patients; complete OS, event, age, sex and grade; fixed before outcome evaluation.",
             "preprocessing": "Official values; finite nonconstant features; at most 2000 highest-variance features. No new imputation or log transform.",
             "output_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir()) if p.is_file()}}
    marker.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Prepared {len(clinical)} CGGA-LGG patients: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "formal_survival_comparison/source/CGGA_LGG")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "formal_survival_comparison/prepared/CGGA_LGG")
    args = parser.parse_args()
    prepare(args.source_dir.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
