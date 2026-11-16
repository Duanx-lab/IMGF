import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import SpectralClustering, KMeans
from scipy.spatial.distance import cdist

def _build_adaptive_similarity(X, k):
    n = X.shape[0]
    k_eff = min(k + 1, n)
    nn = NearestNeighbors(n_neighbors=k_eff, metric='euclidean')
    nn.fit(X)
    (dists, indices) = nn.kneighbors(X)
    avg_dist_sq = np.zeros(n)
    for i in range(n):
        avg_dist_sq[i] = np.mean(dists[i, 1:] ** 2)
    S = np.zeros((n, n))
    for i in range(n):
        for j_idx in range(1, k_eff):
            j = indices[i, j_idx]
            if i >= j:
                continue
            d_sq = dists[i, j_idx] ** 2
            sigma_sq = (avg_dist_sq[i] + avg_dist_sq[j] + d_sq) / 3.0
            sigma_sq = max(sigma_sq, 1e-12)
            val = np.exp(-d_sq / (2.0 * sigma_sq)) / np.sqrt(2.0 * np.pi * sigma_sq)
            S[i, j] = val
            S[j, i] = val
    return (S, indices, dists)

def _build_relative_similarity(X, k):
    n = X.shape[0]
    k_eff = min(k + 1, n)
    nn = NearestNeighbors(n_neighbors=k_eff, metric='euclidean')
    nn.fit(X)
    (dists, indices) = nn.kneighbors(X)
    avg_dist_sq = np.zeros(n)
    for i in range(n):
        avg_dist_sq[i] = np.mean(dists[i, 1:] ** 2)
    S_neighbors = {}
    neighbor_sets = []
    for i in range(n):
        eta_i = set(indices[i, 1:])
        neighbor_sets.append(eta_i)
        S_sum_i = 0.0
        S_i_vals = {}
        for j_idx in range(1, k_eff):
            j = indices[i, j_idx]
            d_sq = dists[i, j_idx] ** 2
            sigma_sq = (avg_dist_sq[i] + avg_dist_sq[j] + d_sq) / 3.0
            sigma_sq = max(sigma_sq, 1e-12)
            val = np.exp(-d_sq / (2.0 * sigma_sq)) / np.sqrt(2.0 * np.pi * sigma_sq)
            S_i_vals[j] = val
            S_sum_i += val
            S_neighbors[i, j] = val
        S_neighbors[i, 'sum'] = S_sum_i
    RS = np.zeros((n, n))
    for i in range(n):
        eta_i = neighbor_sets[i]
        sum_i = S_neighbors.get((i, 'sum'), 1e-12)
        for j in eta_i:
            S_ij = S_neighbors.get((i, j), 0.0)
            RS[i, j] += S_ij / max(sum_i, 1e-12)
        for j in range(n):
            if i != j and i in neighbor_sets[j]:
                S_ji = S_neighbors.get((j, i), 0.0)
                sum_j = S_neighbors.get((j, 'sum'), 1e-12)
                RS[i, j] += S_ji / max(sum_j, 1e-12)
    return RS

def nemo_predict(datasets, n_clusters):
    n_views = len(datasets)
    all_names = sorted(set().union(*(set(d.index) for d in datasets)))
    name_to_union = {name: i for (i, name) in enumerate(all_names)}
    n_union = len(all_names)
    k = max(5, n_union // n_clusters)
    RS_matrices = []
    view_name_lists = []
    for df in datasets:
        X = df.values
        names = df.index.tolist()
        RS = _build_relative_similarity(X, k)
        RS_matrices.append(RS)
        view_name_lists.append(names)
    ARS = np.zeros((n_union, n_union))
    count = np.zeros((n_union, n_union))
    for (RS, names) in zip(RS_matrices, view_name_lists):
        local_idx = [name_to_union[n] for n in names]
        n_local = len(names)
        for li in range(n_local):
            u = local_idx[li]
            for lj in range(n_local):
                v = local_idx[lj]
                ARS[u, v] += RS[li, lj]
                count[u, v] += 1
    count[count == 0] = 1.0
    ARS /= count
    sc = SpectralClustering(n_clusters=n_clusters, affinity='precomputed', assign_labels='discretize', random_state=42)
    try:
        pred = sc.fit_predict(ARS)
    except Exception:
        raise RuntimeError('NEMO spectral clustering failed')
    return (all_names, pred)

def _cross_network_random_walks(Q_matrices, view_name_lists, name_to_union, n_union, num_walks=100, walk_length=20):
    n_views = len(Q_matrices)
    union_to_local = []
    for names in view_name_lists:
        mapping = {}
        for (li, name) in enumerate(names):
            mapping[name_to_union[name]] = li
        union_to_local.append(mapping)
    neighbor_info = []
    for (v_idx, Q) in enumerate(Q_matrices):
        n_local = Q.shape[0]
        neighbors = []
        weights = []
        for i in range(n_local):
            row = Q[i]
            nz = np.where(row > 0)[0]
            nz = nz[nz != i]
            if len(nz) == 0:
                neighbors.append(np.array([i]))
                weights.append(np.array([1.0]))
            else:
                neighbors.append(nz)
                w = row[nz]
                w = w / w.sum()
                weights.append(w)
        neighbor_info.append((neighbors, weights))
    all_walks = []
    for start_union in range(n_union):
        for _ in range(num_walks):
            walk = [start_union]
            current_union = start_union
            for _ in range(walk_length - 1):
                available_views = []
                for v_idx in range(n_views):
                    if current_union in union_to_local[v_idx]:
                        available_views.append(v_idx)
                if not available_views:
                    break
                v_chosen = available_views[np.random.randint(len(available_views))]
                local_idx = union_to_local[v_chosen][current_union]
                (neigh, wgt) = neighbor_info[v_chosen]
                next_local = np.random.choice(neigh[local_idx], p=wgt[local_idx])
                local_name = view_name_lists[v_chosen][next_local]
                next_union = name_to_union[local_name]
                walk.append(next_union)
                current_union = next_union
            all_walks.append(walk)
    return all_walks

def _walks_to_embeddings(walks, n_nodes, n_components=100, window_size=10):
    cooc = np.zeros((n_nodes, n_nodes))
    for walk in walks:
        for (pos_i, node_i) in enumerate(walk):
            win_start = max(0, pos_i - window_size)
            win_end = min(len(walk), pos_i + window_size + 1)
            for pos_j in range(win_start, win_end):
                if pos_i != pos_j:
                    cooc[node_i, walk[pos_j]] += 1
    total = cooc.sum()
    if total == 0:
        raise ValueError('MSNE has no cooccurrences')
    row_sum = cooc.sum(axis=1, keepdims=True)
    col_sum = cooc.sum(axis=0, keepdims=True)
    expected = row_sum @ col_sum / total
    expected[expected == 0] = 1.0
    PMI = cooc / expected
    PMI = np.maximum(np.log(np.maximum(PMI, 1e-12)), 0)
    try:
        (U, S, Vt) = np.linalg.svd(PMI, full_matrices=False)
        n_comp = min(n_components, len(S))
        embeddings = U[:, :n_comp] * np.sqrt(S[:n_comp])
    except np.linalg.LinAlgError:
        raise ValueError('MSNE SVD failed')
    return embeddings

def msne_predict(datasets, n_clusters, k=20, num_walks=100, walk_length=20, embed_size=100, window_size=10):
    n_views = len(datasets)
    all_names = sorted(set().union(*(set(d.index) for d in datasets)))
    name_to_union = {name: i for (i, name) in enumerate(all_names)}
    n_union = len(all_names)
    Q_matrices = []
    view_name_lists = []
    for df in datasets:
        X = df.values
        names = df.index.tolist()
        n_local = len(X)
        (S, indices, _) = _build_adaptive_similarity(X, k)
        S_sparse = np.zeros_like(S)
        for i in range(n_local):
            for j_idx in range(1, min(k + 1, n_local)):
                j = indices[i, j_idx]
                S_sparse[i, j] = S[i, j]
        row_sum = S_sparse.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        P = S_sparse / row_sum
        Pn = P @ P
        Q = (Pn + Pn.T) / 2.0
        Q_matrices.append(Q)
        view_name_lists.append(names)
    walks = _cross_network_random_walks(Q_matrices, view_name_lists, name_to_union, n_union, num_walks=num_walks, walk_length=walk_length)
    embeddings = _walks_to_embeddings(walks, n_union, n_components=embed_size, window_size=window_size)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    pred = km.fit_predict(embeddings)
    return (all_names, pred)
