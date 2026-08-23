import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import json
import itertools
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pinn import BlackScholesPINN
from black_scholes import black_scholes_solution

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 12,
    'axes.labelsize': 13,
    'axes.titlesize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'lines.linewidth': 1.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

# load base config
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="config.json")
args = parser.parse_args()

with open(args.config, "r") as f:
    base_config = json.load(f)

model_name = base_config.get("model_name", "model")

# define hyperparameter grid
learning_rates  = [1e-3, 8e-4, 5e-4]
lambda_pde_vals = [2.0, 3.0, 4.0]
lambda_tc_vals  = [0.1, 0.25, 0.5, 1.0]

combinations = list(itertools.product(learning_rates, lambda_pde_vals, lambda_tc_vals))
print(f"Total combinations: {len(combinations)}")
print(f"Estimated time: {len(combinations) * 1.5:.0f} minutes\n")

# evaluation grid at t=0
S_eval = torch.linspace(base_config["min_S"], base_config["max_S"], 200).view(-1, 1)
t_eval = torch.zeros_like(S_eval)
S_np   = S_eval.numpy().flatten()
C_true = black_scholes_solution(S_np, base_config["K"], base_config["T"],
                                 base_config["r"], base_config["sigma"])

# train and evaluate each combination
results = []

for i, (lr, lam_pde, lam_tc) in enumerate(combinations):
    print(f"Run {i+1}/{len(combinations)} | lr={lr} | λ_pde={lam_pde} | λ_tc={lam_tc}")

    config = base_config.copy()
    config["lr"]          = lr
    config["lambda_data"] = 1.0
    config["lambda_pde"]  = lam_pde
    config["lambda_tc"]   = lam_tc
    config["epochs"]      = 3000

    bs = BlackScholesPINN(config)
    bs.train()
    model = bs.model
    model.eval()

    with torch.no_grad():
        C_pred = model(S_eval, t_eval).numpy().flatten()

    rmse = np.sqrt(np.mean((C_pred - C_true) ** 2))
    mae  = np.mean(np.abs(C_pred - C_true))

    otm      = S_np < base_config["K"]
    atm      = (S_np >= base_config["K"] - 2) & (S_np <= base_config["K"] + 2)
    itm      = S_np > base_config["K"]
    rmse_otm = np.sqrt(np.mean((C_pred[otm] - C_true[otm]) ** 2))
    rmse_atm = np.sqrt(np.mean((C_pred[atm] - C_true[atm]) ** 2))
    rmse_itm = np.sqrt(np.mean((C_pred[itm] - C_true[itm]) ** 2))

    results.append({
        "run":         i + 1,
        "lr":          lr,
        "lambda_pde":  lam_pde,
        "lambda_tc":   lam_tc,
        "rmse":        round(rmse, 6),
        "mae":         round(mae, 6),
        "rmse_otm":    round(rmse_otm, 6),
        "rmse_atm":    round(rmse_atm, 6),
        "rmse_itm":    round(rmse_itm, 6),
        "model_state": model.state_dict()
    })

    print(f"  → RMSE: {rmse:.6f} | MAE: {mae:.6f} | OTM: {rmse_otm:.4f} | ATM: {rmse_atm:.4f} | ITM: {rmse_itm:.4f}\n")

# sort and print top 10
results_sorted = sorted(results, key=lambda x: x["rmse"])

print("\n" + "=" * 85)
print(f"                    GRID SEARCH RESULTS — {model_name}")
print("=" * 85)
print(f"{'Run':<5} {'LR':<8} {'λ_pde':<8} {'λ_tc':<8} {'RMSE':<12} {'MAE':<12} {'ATM RMSE':<12}")
print("-" * 85)
for r in results_sorted[:10]:
    marker = " ← BEST" if r == results_sorted[0] else ""
    print(f"{r['run']:<5} {r['lr']:<8} {r['lambda_pde']:<8} {r['lambda_tc']:<8} {r['rmse']:<12} {r['mae']:<12} {r['rmse_atm']:<12}{marker}")
print("=" * 85)

# save best model and config
best = results_sorted[0]
torch.save(best["model_state"], f"models/{model_name}_gridsearch_best.pth")
base_config["lr"]          = best["lr"]
base_config["lambda_pde"]  = best["lambda_pde"]
base_config["lambda_tc"]   = best["lambda_tc"]
base_config["lambda_data"] = 1.0
with open(f"hyperparameter_tuning/config_best_{model_name}.json", "w") as f:
    json.dump(base_config, f, indent=2)
print(f"\n✅ Best model saved | lr={best['lr']} | λ_pde={best['lambda_pde']} | λ_tc={best['lambda_tc']}")
print(f"   RMSE={best['rmse']} | MAE={best['mae']}")

# save all results
save_results = [{k: v for k, v in r.items() if k != "model_state"} for r in results_sorted]
with open(f"hyperparameter_tuning/grid_search_results_{model_name}.json", "w") as f:
    json.dump(save_results, f, indent=2)
print(f"✅ Results saved to hyperparameter_tuning/grid_search_results_{model_name}.json")

# plot 1: top 10 bar chart
top10     = results_sorted[:10]
labels    = [f"lr={r['lr']}\n$\\lambda_{{pde}}$={r['lambda_pde']}\n$\\lambda_{{tc}}$={r['lambda_tc']}" for r in top10]
rmse_vals = [r["rmse"] for r in top10]
mae_vals  = [r["mae"]  for r in top10]
x         = np.arange(len(labels))
width     = 0.35

fig, ax = plt.subplots(figsize=(10, 5))
bars1 = ax.bar(x - width/2, rmse_vals, width, label="RMSE", color="#2166ac")
bars2 = ax.bar(x + width/2, mae_vals,  width, label="MAE",  color="#b2182b")
for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
ax.set_xlabel("Hyperparameter combination")
ax.set_ylabel("Error")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
ax.legend(frameon=True, edgecolor='#cccccc', fancybox=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(direction='in')
plt.tight_layout()
plt.savefig(f"hyperparameter_tuning/top10_bar_chart_{model_name}.png", facecolor='white')
plt.close()
print(f"Plot 1 saved — top10_bar_chart_{model_name}.png")

# plot 2: rmse heatmap
best_lr         = best["lr"]
lr_results      = [r for r in results if r["lr"] == best_lr]
pde_vals_unique = sorted(set(r["lambda_pde"] for r in lr_results))
tc_vals_unique  = sorted(set(r["lambda_tc"]  for r in lr_results))
heatmap         = np.zeros((len(pde_vals_unique), len(tc_vals_unique)))

for r in lr_results:
    i = pde_vals_unique.index(r["lambda_pde"])
    j = tc_vals_unique.index(r["lambda_tc"])
    heatmap[i, j] = r["rmse"]

fig, ax = plt.subplots(figsize=(7, 5))
im   = ax.imshow(heatmap, cmap="RdYlGn_r", aspect="auto")
cbar = plt.colorbar(im, ax=ax)
cbar.set_label("RMSE", fontsize=11)
cbar.ax.tick_params(labelsize=10)
ax.set_xticks(range(len(tc_vals_unique)))
ax.set_yticks(range(len(pde_vals_unique)))
ax.set_xticklabels([f"$\\lambda_{{tc}}$={v}" for v in tc_vals_unique], fontsize=10)
ax.set_yticklabels([f"$\\lambda_{{pde}}$={v}" for v in pde_vals_unique], fontsize=10)
ax.set_xlabel("Terminal condition weight $\\lambda_{tc}$")
ax.set_ylabel("PDE weight $\\lambda_{pde}$")
for i in range(len(pde_vals_unique)):
    for j in range(len(tc_vals_unique)):
        ax.text(j, i, f"{heatmap[i,j]:.3f}", ha="center", va="center", fontsize=10, color="black")
plt.tight_layout()
plt.savefig(f"hyperparameter_tuning/heatmap_{model_name}.png", facecolor='white')
plt.close()
print(f"Plot 2 saved — heatmap_{model_name}.png")

# plot 3: regional rmse breakdown
otm_vals = [r["rmse_otm"] for r in top10]
atm_vals = [r["rmse_atm"] for r in top10]
itm_vals = [r["rmse_itm"] for r in top10]
x        = np.arange(len(labels))
width    = 0.25

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(x - width, otm_vals, width, label="OTM", color="#67a9cf")
ax.bar(x,         atm_vals, width, label="ATM", color="#2166ac")
ax.bar(x + width, itm_vals, width, label="ITM", color="#b2182b")
ax.set_xlabel("Hyperparameter combination")
ax.set_ylabel("RMSE (\\$)")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
ax.legend(frameon=True, edgecolor='#cccccc', fancybox=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(direction='in')
plt.tight_layout()
plt.savefig(f"hyperparameter_tuning/regional_rmse_{model_name}.png", facecolor='white')
plt.close()
print(f"Plot 3 saved — regional_rmse_{model_name}.png")