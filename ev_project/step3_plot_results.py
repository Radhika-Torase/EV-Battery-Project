# ============================================================
#  STEP 3 - Generate All Plots
#  Run:  python step3_plot_results.py
# ============================================================
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

print("Loading results ...")
with open("outputs/results.json") as f:
    R = json.load(f)

y_te        = np.array(R["y_test"])
y_pred      = np.array(R["y_pred"])
cell_scores = np.array(R["cell_scores"])
mse_list    = np.array(R["mse_per_cell"])
fence       = R["fence"]
faulty      = R["faulty_cells"]         # 1-indexed list
C           = len(cell_scores)
t_axis      = np.arange(len(y_te))

def get_color(cell_1indexed):
    if cell_1indexed in [8, 51, 86]:  return "red"
    if cell_1indexed in [33, 70]:     return "orange"
    return "lightsteelblue"

# ═══════════════════════════════════════════════════════════
# PLOT 1 — All cell voltage predictions
# ═══════════════════════════════════════════════════════════
print("Creating plot 1 — all cell voltages ...")
fig, ax = plt.subplots(figsize=(14, 5))

for i in range(C):
    col = get_color(i + 1)
    lw  = 1.6 if col != "lightsteelblue" else 0.5
    ax.plot(t_axis, y_te[:,   i], color=col, lw=lw,     alpha=0.75)
    ax.plot(t_axis, y_pred[:, i], color=col, lw=lw*0.6, alpha=0.4, ls="--")

ax.set_xlabel("Time Step  (1 step ≈ 10 s)", fontsize=11)
ax.set_ylabel("Cell Voltage (V)", fontsize=11)
ax.set_title(f"All {C} Battery Cell Voltages — Actual (solid) vs Predicted (dashed)\n"
             f"MRE = {R['mean_mre_pct']:.3f}%", fontsize=12)
legend_handles = [
    mpatches.Patch(color="red",           label="Severe fault cells (8, 51, 86)"),
    mpatches.Patch(color="orange",        label="Moderate fault cells (33, 70)"),
    mpatches.Patch(color="lightsteelblue",label="Normal cells"),
    Line2D([0],[0], color="gray", ls="--", label="Predicted"),
]
ax.legend(handles=legend_handles, fontsize=9, loc="upper right")
plt.tight_layout()
plt.savefig("outputs/plot1_all_voltages.png", dpi=150)
plt.close()
print("   Saved → outputs/plot1_all_voltages.png")

# ═══════════════════════════════════════════════════════════
# PLOT 2 — Fault diagnosis (Boxplot + Bar chart)
# ═══════════════════════════════════════════════════════════
print("Creating plot 2 — fault diagnosis ...")
fig, (ax_box, ax_bar) = plt.subplots(1, 2, figsize=(14, 5),
                                      gridspec_kw={"width_ratios": [1, 3]})

# Left: Boxplot
ax_box.boxplot(cell_scores, vert=True, patch_artist=True,
               boxprops=dict(facecolor="steelblue", alpha=0.5),
               medianprops=dict(color="navy", lw=2))
ax_box.axhline(fence, color="red", ls="--", lw=1.8,
               label=f"Upper fence\n{fence:.5f}")
ax_box.set_title("iForest\nAnomaly Detection", fontsize=11)
ax_box.set_ylabel("Anomaly Score", fontsize=10)
ax_box.set_xticks([])
ax_box.legend(fontsize=8)

# Right: Bar chart per cell
bar_colors = [get_color(i+1) for i in range(C)]
ax_bar.bar(np.arange(1, C+1), cell_scores, color=bar_colors,
           width=0.75, edgecolor="none")
ax_bar.axhline(fence, color="red", ls="--", lw=1.8, label="Anomaly threshold")

for i in range(C):
    if (i+1) in faulty:
        ax_bar.annotate(
            f"Cell {i+1}",
            xy=(i+1, cell_scores[i]),
            xytext=(i+1, cell_scores[i] + max(cell_scores)*0.06),
            ha="center", fontsize=7.5, color="darkred",
            arrowprops=dict(arrowstyle="->", color="darkred", lw=0.9))

ax_bar.set_xlabel("Cell Number", fontsize=10)
ax_bar.set_ylabel("Anomaly Score", fontsize=10)
ax_bar.set_title("Per-Cell Anomaly Scores\n(Red bars = detected faults)", fontsize=11)
ax_bar.legend(fontsize=9)

plt.suptitle("Fault Diagnosis Result — iForest + Boxplot", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/plot2_fault_diagnosis.png", dpi=150)
plt.close()
print("   Saved → outputs/plot2_fault_diagnosis.png")

# ═══════════════════════════════════════════════════════════
# PLOT 3 — Cell 8 detailed prediction + relative error
# ═══════════════════════════════════════════════════════════
print("Creating plot 3 — Cell 8 detail ...")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
i = 7   # cell 8 (0-indexed)
ax1.plot(t_axis, y_te[:, i],   color="navy",  lw=1.3, label="Actual Voltage")
ax1.plot(t_axis, y_pred[:, i], color="red",   lw=1.0, ls="--", label="Predicted Voltage")
ax1.set_ylabel("Voltage (V)", fontsize=10)
ax1.set_title("Cell No.8 — Severely Faulty Cell: Predicted vs Actual", fontsize=12)
ax1.legend(fontsize=9)
ax1.grid(alpha=0.3)

re = np.abs(y_te[:, i] - y_pred[:, i]) / (np.abs(y_te[:, i]) + 1e-9) * 100
ax2.plot(t_axis, re, color="green", lw=0.9)
ax2.fill_between(t_axis, re, alpha=0.2, color="green")
ax2.set_xlabel("Time Step (1 step ≈ 10 s)", fontsize=10)
ax2.set_ylabel("Relative Error (%)", fontsize=10)
ax2.set_title(f"Relative Error — MRE = {re.mean():.3f}%", fontsize=11)
ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/plot3_cell8_detail.png", dpi=150)
plt.close()
print("   Saved → outputs/plot3_cell8_detail.png")

# ═══════════════════════════════════════════════════════════
# PLOT 4 — MSE per cell (model accuracy)
# ═══════════════════════════════════════════════════════════
print("Creating plot 4 — MSE per cell ...")
fig, ax = plt.subplots(figsize=(14, 4))
bc = [get_color(i+1) for i in range(C)]
ax.bar(np.arange(1, C+1), mse_list, color=bc, width=0.75, edgecolor="none")
ax.axhline(float(np.mean(mse_list)), color="black", ls="--", lw=1.5,
           label=f"Mean MSE = {np.mean(mse_list):.5f}")
ax.set_xlabel("Cell Number", fontsize=10)
ax.set_ylabel("MSE", fontsize=10)
ax.set_title("GBDT Prediction MSE per Battery Cell", fontsize=12)
legend_handles = [
    mpatches.Patch(color="red",           label="Severe fault cells"),
    mpatches.Patch(color="orange",        label="Moderate fault cells"),
    mpatches.Patch(color="lightsteelblue",label="Normal cells"),
    Line2D([0],[0], color="black", ls="--", label=f"Mean MSE = {np.mean(mse_list):.5f}"),
]
ax.legend(handles=legend_handles, fontsize=9)
plt.tight_layout()
plt.savefig("outputs/plot4_mse_per_cell.png", dpi=150)
plt.close()
print("   Saved → outputs/plot4_mse_per_cell.png")

# ═══════════════════════════════════════════════════════════
# PLOT 5 — SOC and Voltage over time (data overview)
# ═══════════════════════════════════════════════════════════
print("Creating plot 5 — data overview ...")
import pandas as pd
df = pd.read_csv("data/battery_data.csv")
fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)

axes[0].plot(df["soc_pct"].values,        color="steelblue", lw=0.8)
axes[0].set_ylabel("SOC (%)", fontsize=10); axes[0].grid(alpha=0.3)
axes[0].set_title("EV Battery Data Overview", fontsize=12)

axes[1].plot(df["speed_kmh"].values,       color="darkorange", lw=0.8)
axes[1].set_ylabel("Speed (km/h)", fontsize=10); axes[1].grid(alpha=0.3)

axes[2].plot(df["cell_008_V"].values,      color="red",    lw=0.9, label="Cell 8 (faulty)")
axes[2].plot(df["cell_001_V"].values,      color="gray",   lw=0.6, label="Cell 1 (normal)")
axes[2].axvline(2000, color="black", ls="--", lw=1.2, label="Fault injected")
axes[2].set_ylabel("Voltage (V)", fontsize=10)
axes[2].set_xlabel("Sample Index", fontsize=10)
axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/plot5_data_overview.png", dpi=150)
plt.close()
print("   Saved → outputs/plot5_data_overview.png")

# ── Final summary ─────────────────────────────────────────
print("\n" + "="*52)
print("  RESULTS SUMMARY")
print("="*52)
print(f"  Algorithm    : Modified GBDT + iForest + Boxplot")
print(f"  Learning Rate: {0.12}  |  Loss: Absolute Error")
print(f"  Mean MSE     : {R['mean_mse']:.6f}")
print(f"  Mean MRE     : {R['mean_mre_pct']:.3f}%")
print(f"  Detected     : {faulty}")
print(f"  Expected     : [8, 33, 51, 70, 86]")
print("="*52)
print("\n5 plots saved in outputs/ folder")
print("Project complete!")
