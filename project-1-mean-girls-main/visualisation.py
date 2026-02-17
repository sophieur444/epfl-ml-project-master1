# visualisation.py

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------- config ----------
DATA = Path(__file__).resolve().parent / "dataset"
OUT  = Path(__file__).resolve().parent
K_TOP = 20 
SENTINELS = {7, 8, 9, 77, 88, 99, 777, 888, 999, 7777, 8888, 9999}

def load_data():
    x = np.genfromtxt(DATA / "x_train.csv", delimiter=",", dtype=float, skip_header=1)
    y = np.genfromtxt(DATA / "y_train.csv", delimiter=",", dtype=float, skip_header=1)
    return x, y

def replace_sentinels_with_nan(X):
    X = X.copy()
    for s in SENTINELS:
        X[X == s] = np.nan
    return X

def is_categorical(col, max_unique=15):
    vals = col[~np.isnan(col)]
    if vals.size == 0:
        return True
    return np.unique(vals).size <= max_unique

def nanmedian_impute(X):
    X = X.copy()
    for j in range(X.shape[1]):
        col = X[:, j]
        if np.isnan(col).any():
            med = np.nanmedian(col)
            col[np.isnan(col)] = med
            X[:, j] = col
    return X

def correlation_matrix(X):
    # corrcoef attend (features, samples)
    Xc = X - X.mean(axis=0, keepdims=True)
    Xc_std = Xc / (X.std(axis=0, keepdims=True) + 1e-12)
    return np.corrcoef(Xc_std.T) 

def plot_class_distribution(y):
    counts = [np.sum(y == -1), np.sum(y == 1)]
    plt.figure(figsize=(4, 3), dpi=150)
    plt.bar([-1, +1], counts)
    plt.title("Class distribution")
    plt.xlabel("Class")
    plt.ylabel("Sample count")
    plt.tight_layout()
    out = OUT / "class_distribution.png"
    plt.savefig(out)
    plt.close()
    print(f"[saved] {out}")

def plot_corr_heatmap(X, feat_indices):
    C = correlation_matrix(X[:, feat_indices])
    labels = [f"f{idx}" for idx in feat_indices]

    plt.figure(figsize=(5.2, 5.2), dpi=150)  
    im = plt.imshow(C, vmin=-1, vmax=1, cmap="coolwarm", interpolation="nearest")
    plt.xticks(range(len(labels)), labels, rotation=90)
    plt.yticks(range(len(labels)), labels)
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.set_label("Correlation")
    plt.title("Correlation (top continuous features)")
    plt.tight_layout()
    out = OUT / "corr_cont_heatmap.png"
    plt.savefig(out)
    plt.close()
    print(f"[saved] {out}")

if __name__ == "__main__":
    # 1) load
    X, y = load_data()

    # 2) sentinel -> NaN
    X = replace_sentinels_with_nan(X)

    # 3) split cat/cont 
    cat_mask = np.array([is_categorical(X[:, j]) for j in range(X.shape[1])])
    cont_mask = ~cat_mask

    # 4) impute 
    X_imp = nanmedian_impute(X)

    # 5) choose top continuous features by variance
    cont_cols = np.where(cont_mask)[0]
    if cont_cols.size == 0:
        raise RuntimeError("No continuous features detected by the heuristic.")
    variances = np.var(X_imp[:, cont_cols], axis=0)
    top_idx_order = np.argsort(variances)[::-1][:K_TOP]
    top_feats = cont_cols[top_idx_order]

    # 6) figures
    plot_class_distribution(y)
    plot_corr_heatmap(X_imp, top_feats)