"""Univariate + bivariate plots on a stratified 50k sample. Saves PNGs to reports/eda/.
Also a numeric correlation heatmap for redundancy.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C

os.makedirs(C.OUT_DIR, exist_ok=True)
full = C.load_train()
df = C.stratified_sample(full, 50_000)
print("sample rows:", len(df), "attr rate:", round(df[C.TARGET].mean(), 4))

num = [c for c in C.numeric_feature_columns(df) if df[c].dtype != bool]
cats = C.categorical_feature_columns(df) + [C.BOOL_COL]
df[C.BOOL_COL] = df[C.BOOL_COL].astype(int)

# ---- target bar ----
fig, ax = plt.subplots(figsize=(4, 3))
full[C.TARGET].value_counts().sort_index().plot.bar(ax=ax)
ax.set_title("Target (0=stay,1=attrition)"); ax.set_xlabel("")
fig.tight_layout(); fig.savefig(f"{C.OUT_DIR}/target_distribution.png", dpi=90); plt.close(fig)

# ---- numeric: hist by class + box ----
ncol = 4; nrow = int(np.ceil(len(num) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow))
for ax, c in zip(axes.ravel(), num):
    for cls, g in df.groupby(C.TARGET):
        ax.hist(g[c], bins=40, alpha=0.5, density=True, label=f"y={cls}")
    ax.set_title(c, fontsize=9)
for ax in axes.ravel()[len(num):]:
    ax.axis("off")
axes.ravel()[0].legend(fontsize=7)
fig.suptitle("Numeric distributions by class (density)")
fig.tight_layout(); fig.savefig(f"{C.OUT_DIR}/numeric_by_class.png", dpi=85); plt.close(fig)

# ---- numeric: attrition rate by decile (bivariate signal shape) ----
fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow))
for ax, c in zip(axes.ravel(), num):
    try:
        b = pd.qcut(df[c], 10, duplicates="drop")
        r = df.groupby(b, observed=True)[C.TARGET].mean()
        ax.plot(range(len(r)), r.values, marker="o", ms=3)
    except Exception:
        pass
    ax.axhline(full[C.TARGET].mean(), color="r", ls="--", lw=.8)
    ax.set_title(c, fontsize=9)
for ax in axes.ravel()[len(num):]:
    ax.axis("off")
fig.suptitle("Attrition rate by feature decile (red = base rate)")
fig.tight_layout(); fig.savefig(f"{C.OUT_DIR}/numeric_rate_by_decile.png", dpi=85); plt.close(fig)

# ---- categorical: attrition rate per level ----
ncol = 3; nrow = int(np.ceil(len(cats) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.2 * nrow))
for ax, c in zip(axes.ravel(), cats):
    r = df.groupby(c)[C.TARGET].mean().sort_values()
    r.plot.barh(ax=ax)
    ax.axvline(full[C.TARGET].mean(), color="r", ls="--", lw=.8)
    ax.set_title(c, fontsize=9); ax.tick_params(labelsize=7)
for ax in axes.ravel()[len(cats):]:
    ax.axis("off")
fig.suptitle("Attrition rate by categorical level (red = base rate)")
fig.tight_layout(); fig.savefig(f"{C.OUT_DIR}/categorical_rate.png", dpi=85); plt.close(fig)

# ---- correlation heatmap (numeric) ----
corr = df[num].corr()
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
ax.set_xticks(range(len(num))); ax.set_xticklabels(num, rotation=90, fontsize=7)
ax.set_yticks(range(len(num))); ax.set_yticklabels(num, fontsize=7)
fig.colorbar(im, fraction=0.046)
ax.set_title("Numeric feature correlation")
fig.tight_layout(); fig.savefig(f"{C.OUT_DIR}/correlation_heatmap.png", dpi=90); plt.close(fig)

# save high-corr pairs
pairs = []
cm = corr.abs()
for i in range(len(num)):
    for j in range(i + 1, len(num)):
        if cm.iloc[i, j] >= 0.5:
            pairs.append((num[i], num[j], round(corr.iloc[i, j], 3)))
pd.DataFrame(pairs, columns=["f1", "f2", "corr"]).sort_values(
    "corr", key=abs, ascending=False).to_csv(f"{C.OUT_DIR}/high_corr_pairs.csv", index=False)
print("high-corr (|r|>=0.5) pairs:", pairs)
print("wrote plots to reports/eda/")
