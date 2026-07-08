# ============================================================
#  STEP 2 - Train Modified GBDT + iForest Anomaly Detection
#  Run:  python step2_train_model.py
#  Time: ~3-6 minutes on a normal laptop
# ============================================================
import numpy as np
import pandas as pd
import json
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble      import GradientBoostingRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics       import mean_squared_error

# ── Hyperparameters (from the research paper) ─────────────
WINDOW       = 20    # history window (20 samples = ~3 min)
PRED_STEPS   = 20    # predict 20 steps ahead (~3 min)
LEARNING_RATE = 0.12  # optimal LR from paper (Figure 3)
N_ESTIMATORS  = 60

print("="*52)
print("  EV Battery Fault Detection System")
print("  Algorithm: Modified GBDT + iForest + Boxplot")
print("="*52)

# ── 1. Load data ──────────────────────────────────────────
print("\n[1/4] Loading dataset ...")
df  = pd.read_csv("data/battery_data.csv")
cc  = [c for c in df.columns if c.startswith("cell_")]
sc  = ["speed_kmh","current_A","soc_pct","insulation_kohm","temperature_C"]
V   = df[cc].values   # voltage matrix  shape (3000, 96)
S   = df[sc].values   # state matrix    shape (3000,  5)
N, C = V.shape
print(f"   Samples={N}  Cells={C}")

# ── 2. Build feature windows ──────────────────────────────
print("\n[2/4] Building feature windows ...")
# For each time t we summarise the last WINDOW samples:
#   voltage stats per cell (mean, std, min, max)  → 4 x 96 = 384
#   state stats            (mean, std)            → 2 x  5 =  10
# Total = 394 features (manageable size)
X_list, y_list = [], []
for t in range(WINDOW, N - PRED_STEPS, 2):   # stride=2 for speed
    vw = V[t - WINDOW : t, :]       # shape (WINDOW, 96)
    sw = S[t - WINDOW : t, :]       # shape (WINDOW,  5)
    feats = np.concatenate([
        vw.mean(0), vw.std(0), vw.min(0), vw.max(0),   # 384
        sw.mean(0), sw.std(0)                            #  10
    ])
    X_list.append(feats)
    y_list.append(V[t : t + PRED_STEPS, :].mean(0))    # target

X = np.array(X_list)   # (windows, 394)
y = np.array(y_list)   # (windows,  96)
print(f"   Feature matrix : {X.shape}")
print(f"   Target  matrix : {y.shape}")

# Train / test split 80/20
split = int(len(X) * 0.8)
X_tr, X_te = X[:split], X[split:]
y_tr, y_te = y[:split], y[split:]

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

# ── 3. Train Modified GBDT (1 model per cell) ─────────────
print(f"\n[3/4] Training {C} GBDT models ...")
print("      Please wait — this takes a few minutes ...\n")
preds    = []
mse_list = []

for i in range(C):
    model = GradientBoostingRegressor(
        n_estimators  = N_ESTIMATORS,
        learning_rate = LEARNING_RATE,
        loss          = "absolute_error",   # best loss from paper
        max_depth     = 3,
        subsample     = 0.8,
        random_state  = 42
    )
    model.fit(X_tr_s, y_tr[:, i])
    pred = model.predict(X_te_s)
    preds.append(pred)
    mse_list.append(mean_squared_error(y_te[:, i], pred))

    if (i + 1) % 12 == 0:
        print(f"   Cell {i+1:2d}/{C} done — MSE so far: {np.mean(mse_list):.6f}")

y_pred = np.column_stack(preds)   # (n_test, 96)
mre = float(np.mean(
    np.abs(y_te - y_pred) / (np.abs(y_te) + 1e-9)) * 100)

print(f"\n   Mean MSE : {np.mean(mse_list):.6f}")
print(f"   Mean MRE : {mre:.3f}%   (paper reports ~0.35%)")

# ── 4. Anomaly Detection — iForest + Boxplot ──────────────
print("\n[4/4] Running anomaly detection ...")

# iForest on predicted voltages
iforest = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
iforest.fit(y_pred)

# Anomaly score per window (higher = more anomalous)
raw_score = -iforest.score_samples(y_pred)          # shape (n_test,)

# Weight by prediction residual → per-cell score
residuals   = np.abs(y_te - y_pred)                 # (n_test, 96)
cell_scores = (raw_score[:, None] * residuals).mean(0)  # (96,)

# Boxplot fencing (Tukey method)
Q1    = np.percentile(cell_scores, 25)
Q3    = np.percentile(cell_scores, 75)
IQR   = Q3 - Q1
fence = Q3 + 1.5 * IQR

faulty_idx   = np.where(cell_scores > fence)[0]          # 0-indexed
faulty_cells = [int(i + 1) for i in faulty_idx]          # 1-indexed

print(f"   Boxplot upper fence : {fence:.6f}")
print(f"   Faulty cells found  : {faulty_cells}")
print(f"   Expected (injected) : [8, 33, 51, 70, 86]")

# ── Save results to JSON ──────────────────────────────────
results = {
    "mean_mse"    : float(np.mean(mse_list)),
    "mean_mre_pct": mre,
    "fence"       : float(fence),
    "faulty_cells": faulty_cells,
    "cell_scores" : cell_scores.tolist(),
    "mse_per_cell": [float(x) for x in mse_list],
    "y_test"      : y_te.tolist(),
    "y_pred"      : y_pred.tolist(),
}
with open("outputs/results.json", "w") as f:
    json.dump(results, f)

print("\nResults saved → outputs/results.json")
print("Next: python step3_plot_results.py")
