"""Missingness masks, graph fusion, diffusion maps and clustering."""
from pathlib import Path
import hashlib
import json
import os
import random
import subprocess
import time
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, spectral_clustering
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]


def r_cli_path(path):
    """Prefer project-relative paths to avoid Windows locale issues in R."""
    value = Path(path)
    if not value.is_absolute():
        return str(value)
    try:
        return str(value.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(value)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(config, paths):
    payload = {"config": config, "files": {str(p): sha256(p) for p in sorted(paths)}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_data(folder):
    folder = Path(folder)
    datasets = []
    for number in (2, 3, 1):
        frame = pd.read_csv(folder / f"omics{number}.txt", sep="\t", index_col=0).T
        frame.index = frame.index.astype(str)
        if not frame.index.is_unique or not frame.columns.is_unique:
            raise ValueError("Duplicate sample or feature IDs")
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError("Nonfinite input values")
        datasets.append(frame)
    labels = pd.read_csv(folder / "clusters.txt", sep="\t", index_col=0)
    truth = labels.set_index("subjects")["cluster.id"]
    truth.index = truth.index.astype(str)
    if not truth.index.is_unique:
        raise ValueError("Duplicate truth IDs")
    ids = sorted(datasets[0].index)
    if any(set(d.index) != set(ids) for d in datasets) or set(truth.index) != set(ids):
        raise ValueError("Input omics and ground truth have inconsistent ID sets")
    return [d.loc[ids] for d in datasets], truth.loc[ids]


def split_views(datasets, scenario, ratio, seed):
    ids = np.array(sorted(datasets[0].index))
    rng = np.random.RandomState(seed)
    shuffled = ids[rng.permutation(len(ids))]
    n_common = int(round(len(ids) * ratio))
    common = set(shuffled[:n_common])
    if scenario == "complete":
        keep = [set(ids)] * 3
    elif scenario == "all_missing":
        groups = np.array_split(shuffled[n_common:], 3)
        keep = [common | set(g) for g in groups]
    else:
        complete_idx = ["mRNA_complete", "Protein_complete", "Methyl_complete"].index(scenario)
        groups = iter(np.array_split(shuffled[n_common:], 2))
        keep = [set(ids) if i == complete_idx else common | set(next(groups)) for i in range(3)]
    result = [d.loc[sorted(s)] for d, s in zip(datasets, keep)]
    mask = pd.DataFrame({name: [s in view.index for s in ids]
                         for name, view in zip(["mRNA", "Protein", "Methyl"], result)}, index=ids)
    mask.index.name = "sample_id"
    return result, mask


def diffusion_map(graph, components):
    w = graph.to_numpy(dtype=float)
    if not np.isfinite(w).all() or np.any(w < -1e-12):
        raise ValueError("Invalid diffusion affinity")
    w = np.maximum(w, 0)
    w = (w + w.T) / 2
    degree = w.sum(axis=1)
    if not np.isfinite(degree).all() or np.any(degree <= 0):
        raise ValueError("Invalid diffusion degree")
    inv = 1 / np.sqrt(degree)
    symmetric = inv[:, None] * w * inv[None, :]
    values, vectors = np.linalg.eigh(symmetric)
    order = np.argsort(-values)
    values, vectors = values[order], vectors[:, order]
    count = min(components, len(values)-1)
    embedding = np.zeros((len(values), components))
    for i in range(count):
        if values[i+1] > 1e-10:
            embedding[:, i] = values[i+1] * inv * vectors[:, i+1]
    info = {"positive_nontrivial_components": int(np.sum(values[1:count+1] > 1e-10)),
            "requested_components": components, "eigenvalues": values[:components+2].tolist(),
            "rank": int(np.linalg.matrix_rank(embedding))}
    return pd.DataFrame(embedding, index=graph.index,
                        columns=[f"DC{i+1}" for i in range(components)]), info


def align_and_merge_dm_embeddings(embeddings, modality_names=None):
    """Align modality-specific DM coordinates and average duplicate sample IDs."""
    if len(embeddings) < 2:
        raise ValueError("At least two modality DM embeddings are required")
    names = list(modality_names or [f"modality{i+1}" for i in range(len(embeddings))])
    if len(names) != len(embeddings) or len(set(names)) != len(names):
        raise ValueError("Modality names must be present and unique")
    columns = list(embeddings[0].columns)
    components = len(columns)
    if components < 1:
        raise ValueError("DM embeddings must contain at least one component")
    prepared = []
    for name, embedding in zip(names, embeddings):
        frame = embedding.copy()
        frame.index = frame.index.astype(str)
        if not frame.index.is_unique:
            raise ValueError(f"Duplicate sample IDs in {name} DM embedding")
        if list(frame.columns) != columns:
            raise ValueError("Modality DM embeddings must use identical component columns")
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite values in {name} DM embedding")
        prepared.append(frame.astype(float))

    reference_index = max(range(len(prepared)), key=lambda i: (len(prepared[i]), -i))
    reference = prepared[reference_index]
    reference_name = names[reference_index]
    aligned = []
    transforms = []
    minimum_shared = max(components + 1, 3)
    for index, (name, frame) in enumerate(zip(names, prepared)):
        if index == reference_index:
            aligned.append(frame)
            transforms.append({"modality": name, "shared_with_reference": len(frame),
                               "scale": 1.0, "rms_alignment_error": 0.0,
                               "is_reference": True})
            continue
        shared = sorted(set(reference.index).intersection(frame.index))
        if len(shared) < minimum_shared:
            raise ValueError(
                f"DM alignment for {name} requires at least {minimum_shared} samples "
                f"shared with {reference_name}; found {len(shared)}")
        target_shared = frame.loc[shared].to_numpy(dtype=float)
        reference_shared = reference.loc[shared].to_numpy(dtype=float)
        target_center = target_shared.mean(axis=0)
        reference_center = reference_shared.mean(axis=0)
        target_centered = target_shared - target_center
        reference_centered = reference_shared - reference_center
        denominator = float(np.sum(target_centered ** 2))
        if not np.isfinite(denominator) or denominator <= np.finfo(float).eps:
            raise ValueError(f"Degenerate shared DM coordinates for {name}")
        left, singular_values, right = np.linalg.svd(
            target_centered.T @ reference_centered, full_matrices=False)
        rotation = left @ right
        scale = float(singular_values.sum() / denominator)
        values = (frame.to_numpy(dtype=float) - target_center) @ rotation * scale + reference_center
        transformed = pd.DataFrame(values, index=frame.index, columns=columns)
        fitted_shared = transformed.loc[shared].to_numpy(dtype=float)
        rms = float(np.sqrt(np.mean((fitted_shared - reference_shared) ** 2)))
        aligned.append(transformed)
        transforms.append({"modality": name, "shared_with_reference": len(shared),
                           "scale": scale, "rms_alignment_error": rms,
                           "is_reference": False})

    union_ids = sorted(set().union(*(set(frame.index) for frame in aligned)))
    totals = pd.DataFrame(0.0, index=union_ids, columns=columns)
    counts = pd.Series(0, index=union_ids, dtype=int)
    for frame in aligned:
        totals.loc[frame.index] += frame.to_numpy(dtype=float)
        counts.loc[frame.index] += 1
    if (counts <= 0).any():
        raise ValueError("A union sample has no DM coordinates")
    merged = totals.div(counts, axis=0)
    if not np.isfinite(merged.to_numpy()).all():
        raise ValueError("Nonfinite values after DM embedding merge")
    coverage = {str(level): int((counts == level).sum())
                for level in sorted(counts.unique())}
    diagnostics = {
        "method": "similarity_procrustes_then_mean_by_sample_id",
        "reference_modality": reference_name,
        "union_samples": len(union_ids),
        "coverage_counts": coverage,
        "transforms": transforms,
    }
    return merged, aligned, diagnostics


def run_r_affs(embedding, output, config):
    """Apply the code_integrao affs() kernel to the unified DM representation."""
    output = Path(output)
    input_path = output / "dm_embedding.csv"
    raw_graph_path = output / "unified_affinity_raw.csv"
    embedding.to_csv(input_path)
    command = [config["rscript"], "--vanilla", "src/code_integrao_fusion.R",
               "--affs", r_cli_path(input_path), r_cli_path(raw_graph_path)]
    start = time.perf_counter()
    if config.get("output_profile") == "screening":
        proc = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace")
        if proc.stdout:
            print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n")
    else:
        with (output / "r_affs.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - start
    if proc.returncode:
        if config.get("output_profile") == "screening":
            detail = (proc.stdout or "").strip().splitlines()
            suffix = "\n".join(detail[-8:]) if detail else "no R output"
            raise RuntimeError(f"R affs failed:\n{suffix}")
        raise RuntimeError("R affs failed; see r_affs.log")
    graph = pd.read_csv(raw_graph_path, index_col=0)
    graph.index = graph.index.astype(str)
    graph.columns = graph.columns.astype(str)
    if set(graph.index) != set(embedding.index) or set(graph.columns) != set(embedding.index):
        raise ValueError("affs graph IDs do not match the unified DM representation")
    graph = graph.loc[embedding.index, embedding.index]
    if not np.isfinite(graph.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite unified affs graph")
    graph.to_csv(output / "union_graph.csv.gz")
    raw_graph_path.unlink()
    return graph, wall


def dm_predict(graphs, output, config, n_clusters=None, modality_names=None):
    """Create per-modality DM coordinates and cluster their ID-aligned merge."""
    output = Path(output)
    components = int(config["dm_components"])
    if components < 1:
        raise ValueError("DM components must be a positive integer")
    if len(graphs) != 3:
        raise ValueError("The current IMGF workflow requires three modality graphs")
    modality_names = list(modality_names or ["mRNA", "Protein", "Methyl"])
    if len(modality_names) != len(graphs):
        raise ValueError("Modality names must match the number of fused graphs")
    dm_start = time.perf_counter()
    embeddings, modality_diagnostics = [], []
    for number, (name, graph) in enumerate(zip(modality_names, graphs), 1):
        embedding, info = diffusion_map(graph, components)
        embedding.to_csv(output / f"dm_embedding_modality{number}.csv")
        embeddings.append(embedding)
        modality_diagnostics.append({"modality": name, "samples": len(graph), **info})
    diagnostics = {
        "mode": "per_modality_dm_then_affs",
        "requested_components": components,
        "positive_nontrivial_components": min(
            item["positive_nontrivial_components"] for item in modality_diagnostics),
        "rank": min(item["rank"] for item in modality_diagnostics),
        "eigenvalues": modality_diagnostics[0]["eigenvalues"],
        "modalities": modality_diagnostics,
        "overlap_rule": "similarity Procrustes alignment on shared IDs, then mean duplicate rows",
    }
    save_json(output / "dm_diagnostics.json", diagnostics)
    failures = [item for item in modality_diagnostics
                if item["positive_nontrivial_components"] < components or item["rank"] < components]
    if failures:
        detail = "; ".join(
            f"{item['modality']}={item['positive_nontrivial_components']} positive, rank {item['rank']}"
            for item in failures)
        raise ValueError(f"Degenerate modality DM: {detail}; {components} components required")

    merged, aligned, alignment_info = align_and_merge_dm_embeddings(embeddings, modality_names)
    for number, embedding in enumerate(aligned, 1):
        embedding.to_csv(output / f"dm_embedding_aligned{number}.csv")
    merged.to_csv(output / "dm_embedding.csv")
    diagnostics["alignment"] = alignment_info
    reference_name = alignment_info["reference_modality"]
    reference_info = next(item for item in modality_diagnostics if item["modality"] == reference_name)
    diagnostics["eigenvalues"] = reference_info["eigenvalues"]
    diagnostics["unified_samples"] = len(merged)
    save_json(output / "dm_diagnostics.json", diagnostics)
    dm_seconds = time.perf_counter() - dm_start

    unified_graph, affs_wall_seconds = run_r_affs(merged, output, config)
    diagnostics["unified_affinity"] = {
        "method": "code_integrao affs",
        "rows": len(unified_graph),
        "columns": len(unified_graph.columns),
    }
    save_json(output / "dm_diagnostics.json", diagnostics)
    cluster_number = int(
        config["simulation"]["clusters"] if n_clusters is None else n_clusters
    )
    if np.unique(merged.values, axis=0).shape[0] < cluster_number:
        raise ValueError("Degenerate unified DM: fewer distinct points than clusters")
    cluster_start = time.perf_counter()
    labels = KMeans(n_clusters=cluster_number, random_state=config["seed"],
                    n_init=config["kmeans_n_init"]).fit_predict(merged)
    ids = list(merged.index)
    if len(np.unique(labels)) != cluster_number:
        raise ValueError("Degenerate clustering: fewer populated clusters than requested")
    diagnostics["clustering"] = {
        "method": "kmeans",
        "input": "dm_embedding.csv",
        "clusters": cluster_number,
        "second_affs_graph_use": "network visualization only",
    }
    save_json(output / "dm_diagnostics.json", diagnostics)
    return ids, labels, {
        "per_modality_dm_alignment_seconds": dm_seconds,
        "unified_affs_r_wall_seconds": affs_wall_seconds,
        "kmeans_seconds": time.perf_counter() - cluster_start,
    }


def run_r_fusion(input_dir, output, config):
    start = time.perf_counter()
    command = [config["rscript"], "--vanilla", "src/code_integrao_fusion.R",
               r_cli_path(input_dir), r_cli_path(output),
               str(config["iterations"]), str(config["fusion_knn"])]
    if config.get("output_profile") == "screening":
        proc = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace")
        if proc.stdout:
            print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n")
    else:
        with (Path(output) / "r_fusion.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    wall = time.perf_counter()-start
    if proc.returncode:
        if config.get("output_profile") == "screening":
            detail = (proc.stdout or "").strip().splitlines()
            raise RuntimeError("R fusion failed" + (f": {detail[-1]}" if detail else ""))
        raise RuntimeError("R fusion failed; see r_fusion.log")
    timing = pd.read_csv(Path(output) / "r_timing.csv").iloc[0].to_dict()
    timing["r_wall_seconds"] = wall
    timing["r_io_startup_seconds"] = max(0, wall-timing["r_compute_seconds"])
    graphs = [pd.read_csv(Path(output) / f"fused{i}.csv", index_col=0) for i in (1, 2, 3)]
    return graphs, timing


def predict(method, datasets, input_dir, output, config):
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    if method == "IMGF":
        graphs, timing = run_r_fusion(input_dir, output, config)
        save_json(Path(output) / "timing_components.json", timing)
        ids, pred, downstream_timing = dm_predict(graphs, output, config)
        timing.update(downstream_timing)
        save_json(Path(output) / "timing_components.json", timing)
    elif method == "LegacyFusion":
        from legacy_fusion import run_fusion_r
        graphs, _ = run_fusion_r(datasets, iterations=config["iterations"])
        for i, graph in enumerate(graphs, 1):
            graph.to_csv(Path(output) / f"fused{i}.csv")
        ids, pred, timing = dm_predict(graphs, output, config)
    elif method == "IntegrAO":
        import torch
        torch.manual_seed(config["seed"])
        torch.set_num_threads(config["threads"])
        from integrao.integrater import integrao_integrater
        model = integrao_integrater(datasets, neighbor_size=20, embedding_dims=64,
                    fusing_iteration=30, normalization_factor=1.0,
                    alighment_epochs=config["integrao_epochs"], beta=1.0, mu=0.5,
                    random_state=config["seed"])
        model.network_diffusion()
        embedding, similarity, _ = model.unsupervised_alignment()
        if not np.isfinite(embedding.values).all():
            raise ValueError("Nonfinite IntegrAO embedding")
        embedding.to_csv(Path(output) / "embedding.csv")
        pred = spectral_clustering(similarity, n_clusters=config["simulation"]["clusters"],
                                  assign_labels="kmeans", random_state=config["seed"])
        ids, timing = list(embedding.index), {}
    else:
        from baselines_local import nemo_predict, msne_predict
        if method == "NEMO":
            ids, pred = nemo_predict(datasets, config["simulation"]["clusters"])
        elif method == "MSNE":
            ids, pred = msne_predict(datasets, config["simulation"]["clusters"], **config["msne"])
        else:
            raise ValueError(f"Unknown method: {method}")
        timing = {}
    return ids, np.asarray(pred), timing


def evaluate(ids, pred, truth):
    if len(set(ids)) != len(ids) or set(ids) != set(truth.index):
        raise ValueError("Prediction IDs do not match evaluation population")
    true = truth.loc[ids].values
    return {"NMI": float(normalized_mutual_info_score(true, pred)),
            "ARI": float(adjusted_rand_score(true, pred))}
