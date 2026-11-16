import numpy as np
import pandas as pd

def _affs(X):
    m = X.shape[0]
    dota = np.sum(X * X, axis=1) / 2
    dis = X @ X.T
    for i in range(m):
        dis[i, :] = 2 * (-dis[i, :] + dota + dota[i])
    dis[dis < 0] = 0
    s = np.zeros(m)
    for i in range(m):
        s[i] = np.median(np.sort(np.sqrt(dis[i, :]))[0:5])
    km = np.exp(-dis / (s[:, None] * s[None, :]))
    return km

def _stable_normalized(W):
    rowSum = W.sum(axis=1) - np.diag(W)
    rowSum[rowSum == 0] = 1
    W = W / (2 * rowSum[:, None])
    np.fill_diagonal(W, 0.5)
    W = (W + W.T) / 2
    return W

def _knn_sparsify(W, K=20):
    Wk = W.copy()
    n = Wk.shape[0]
    for i in range(n):
        cutoff = np.sort(Wk[i, :])[::-1][K - 1]
        Wk[i, Wk[i, :] < cutoff] = 0
    rs = Wk.sum(axis=1)
    rs[rs == 0] = 1
    Wk = Wk / rs[:, None]
    Wk = Wk + Wk.T
    return Wk

def _scaling_normalization(P, c, n_m):
    tau = c / n_m
    n = P.shape[0]
    denom = 2 * (P.sum(axis=1) - np.diag(P))
    P_prime = np.zeros_like(P)
    valid = denom > 0
    P_prime[valid, :] = P[valid, :] / denom[valid, None] * tau
    np.fill_diagonal(P_prime, 1 - 0.5 * tau)
    return P_prime

def _integrAO_fusion(graphs, names, iterations=5):
    v = len(graphs)
    common = set(names[0])
    for n in names[1:]:
        common &= set(n)
    for i in range(v):
        graphs[i] = _knn_sparsify(_stable_normalized(graphs[i]), K=20)
    for t in range(iterations):
        new_graphs = []
        for m in range(v):
            current = graphs[m]
            n_m = current.shape[0]
            ids_m = names[m]
            sum_mat = np.zeros((n_m, n_m))
            for k in range(v):
                if k == m:
                    continue
                other = graphs[k]
                ids_k = names[k]
                P_prime = np.zeros((n_m, n_m))
                common_sorted = sorted(common)
                m_pos = {s: i for (i, s) in enumerate(ids_m)}
                k_pos = {s: j for (j, s) in enumerate(ids_k)}
                m_idx = [m_pos[s] for s in common_sorted]
                k_idx = [k_pos[s] for s in common_sorted]
                P_prime[np.ix_(m_idx, m_idx)] = other[np.ix_(k_idx, k_idx)]
                P_scaled = _scaling_normalization(P_prime, len(common), n_m)
                term = current @ P_scaled @ current.T
                term = _stable_normalized(term)
                sum_mat += term
            new_graphs.append(sum_mat / (v - 1))
        for i in range(v):
            graphs[i] = _knn_sparsify(new_graphs[i], K=20)
    return graphs

def run_fusion_r(datasets, iterations=5):
    from integrao.util import data_indexing
    (_, _, dict_si, _, _, _) = data_indexing(datasets)
    names = [list(d.index) for d in datasets]
    graphs = []
    for d in datasets:
        X = d.values.astype(float)
        X = (X - X.mean(axis=0)) / X.std(axis=0)
        X = np.nan_to_num(X)
        graphs.append(_affs(X))
    fused = _integrAO_fusion(graphs, names, iterations)
    fused_dfs = [pd.DataFrame(W, index=n, columns=n) for (W, n) in zip(fused, names)]
    return (fused_dfs, dict_si)
