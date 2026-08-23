import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# result files to compare
RESULT_A = "evaluation/sin_baseline/results_sin_baseline.json"
RESULT_B = "evaluation/tanh_baseline/results_tanh_baseline.json"
# load results
with open(RESULT_A) as f:
    a = json.load(f)
with open(RESULT_B) as f:
    b = json.load(f)

metrics = ["rmse", "mae", "rmse_otm", "rmse_atm", "rmse_itm", "mae_otm", "mae_atm", "mae_itm"]
labels  = ["RMSE", "MAE", "RMSE OTM", "RMSE ATM", "RMSE ITM", "MAE OTM", "MAE ATM", "MAE ITM"]

name_a = a["model_name"]
name_b = b["model_name"]

# print comparison table
col = 18
print("=" * (10 + col * 2 + 12))
print(f"{'Metric':<10} {name_a:>{col}} {name_b:>{col}} {'Winner':>12}")
print("-" * (10 + col * 2 + 12))
for metric, label in zip(metrics, labels):
    val_a = a[metric]
    val_b = b[metric]
    winner = name_a if val_a < val_b else name_b
    print(f"{label:<10} {val_a:>{col}.6f} {val_b:>{col}.6f} {winner:>12}")
print("=" * (10 + col * 2 + 12))

# rmse by time point
print("\nRMSE by time:")
print(f"{'t':<8} {name_a:>{col}} {name_b:>{col}}")
print("-" * (8 + col * 2 + 2))
for t in a["rmse_by_time"]:
    va = a["rmse_by_time"][t]
    vb = b["rmse_by_time"].get(t, float("nan"))
    print(f"{t:<8} {va:>{col}.6f} {vb:>{col}.6f}")

# save csv
out_dir = "comparison"
with open(f"{out_dir}/comparison_{name_a}_vs_{name_b}.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Metric", name_a, name_b, "Winner"])
    for metric, label in zip(metrics, labels):
        val_a = a[metric]
        val_b = b[metric]
        winner = name_a if val_a < val_b else name_b
        writer.writerow([label, round(val_a, 6), round(val_b, 6), winner])
print(f"\n✅ CSV saved — comparison_{name_a}_vs_{name_b}.csv")

# bar chart
vals_a = [a[m] for m in metrics]
vals_b = [b[m] for m in metrics]
x      = np.arange(len(labels))
width  = 0.35

fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(x - width/2, vals_a, width, label=name_a, color="royalblue", alpha=0.8)
ax.bar(x + width/2, vals_b, width, label=name_b, color="crimson",   alpha=0.8)
ax.set_title(f"Metric Comparison: {name_a} vs {name_b}", fontsize=14, fontweight="bold")
ax.set_xlabel("Metric", fontsize=11)
ax.set_ylabel("Error", fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(f"{out_dir}/comparison_{name_a}_vs_{name_b}.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"✅ Chart saved — comparison_{name_a}_vs_{name_b}.png")
