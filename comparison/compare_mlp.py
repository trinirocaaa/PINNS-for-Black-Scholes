import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# thesis plot styling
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

import csv
from black_scholes import black_scholes_solution

MODELS = [
    ("PINN (clean)",  "configs/sin_final_v2.json"),
    ("PINN (noisy)",  "configs/sin_noisy.json"),
    ("MLP  (clean)",  "configs/mlp_baseline.json"),
    ("MLP  (noisy)",  "configs/mlp_noisy.json"),
]

def load_model(config):
    net = config.get("network", "sin")
    if net == "mlp":
        from network_mlp import MLP
        model = MLP()
    elif net == "sin":
        from network_sin import PINN
        model = PINN()
    else:
        from network_tanh import PINN
        model = PINN()
    model.load_state_dict(torch.load(config["model_path"], map_location="cpu"))
    model.eval()
    return model

ref_config = json.load(open(MODELS[0][1]))
K, T, r, sigma = ref_config["K"], ref_config["T"], ref_config["r"], ref_config["sigma"]
min_S, max_S   = ref_config["min_S"], ref_config["max_S"]

S_eval = torch.linspace(min_S, max_S, 200).view(-1, 1)
t_eval = torch.zeros_like(S_eval)
S_np   = S_eval.numpy().flatten()
C_true = black_scholes_solution(S_np, K, T, r, sigma)

otm_mask = S_np < K
atm_mask = (S_np >= K - 2) & (S_np <= K + 2)
itm_mask = S_np > K

results = []
predictions = {}

for label, cfg_path in MODELS:
    config = json.load(open(cfg_path))
    model  = load_model(config)
    with torch.no_grad():
        C_pred = model(S_eval, t_eval).numpy().flatten()
    rmse     = float(np.sqrt(np.mean((C_pred - C_true) ** 2)))
    mae      = float(np.mean(np.abs(C_pred - C_true)))
    rmse_otm = float(np.sqrt(np.mean((C_pred[otm_mask] - C_true[otm_mask]) ** 2)))
    rmse_atm = float(np.sqrt(np.mean((C_pred[atm_mask] - C_true[atm_mask]) ** 2)))
    rmse_itm = float(np.sqrt(np.mean((C_pred[itm_mask] - C_true[itm_mask]) ** 2)))
    results.append((label, rmse, mae, rmse_otm, rmse_atm, rmse_itm))
    predictions[label] = C_pred

header = f"{'Model':<18} {'RMSE':<10} {'MAE':<10} {'OTM':<10} {'ATM':<10} {'ITM':<10}"
print("=" * len(header))
print("   PINN vs MLP — evaluated against clean BSM")
print("=" * len(header))
print(header)
print("-" * len(header))
for label, rmse, mae, rmse_otm, rmse_atm, rmse_itm in results:
    print(f"{label:<18} {rmse:<10.4f} {mae:<10.4f} {rmse_otm:<10.4f} {rmse_atm:<10.4f} {rmse_itm:<10.4f}")
print("=" * len(header))

os.makedirs("comparison", exist_ok=True)
with open("comparison/pinn_vs_mlp.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Model", "RMSE", "MAE", "RMSE_OTM", "RMSE_ATM", "RMSE_ITM"])
    for row in results:
        writer.writerow(row)
print("\nTable saved to comparison/pinn_vs_mlp.csv")

# plot 1: noisy price comparison
fig, ax = plt.subplots(figsize=(7, 4.5))

ax.plot(S_np, C_true, '-', color='black', linewidth=2, label='BSM analytical', zorder=5)
ax.plot(S_np, predictions["PINN (noisy)"], '--', color='#2166ac', linewidth=1.5,
        label='PINN (noisy)', zorder=4)
ax.plot(S_np, predictions["MLP  (noisy)"], '-.', color='#b2182b', linewidth=1.5,
        label='MLP (noisy)', zorder=3)
ax.axvline(x=K, color='#666666', linestyle=':', linewidth=0.7)
ax.text(K + 0.3, 1, r'$K = 20$', fontsize=10, color='#666666')

ax.set_xlabel('Stock price $S$ (\\$)')
ax.set_ylabel('Call option price $C$ (\\$)')
ax.legend(loc='upper left', frameon=True, edgecolor='#cccccc', fancybox=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(direction='in')

plt.tight_layout()
plt.savefig('comparison/noisy_price_comparison.png', facecolor='white')
plt.close()
print("Plot 1 saved: comparison/noisy_price_comparison.png")

# plot 2: regional rmse bar chart
regions = ['Overall', 'OTM', 'ATM', 'ITM']
masks   = {
    'Overall': np.ones(len(S_np), dtype=bool),
    'OTM': otm_mask, 'ATM': atm_mask, 'ITM': itm_mask
}

model_order = ["MLP  (clean)", "PINN (clean)", "MLP  (noisy)", "PINN (noisy)"]
bar_colors  = ['#b2182b', '#2166ac', '#ef8a62', '#67a9cf']
hatches     = ['', '', '///', '///']

rmse_data = {}
for name in model_order:
    rmse_data[name] = [np.sqrt(np.mean((predictions[name][masks[r]] - C_true[masks[r]])**2))
                       for r in regions]

fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(regions))
n = len(model_order)
w = 0.19

for i, name in enumerate(model_order):
    bars = ax.bar(x + (i - n/2 + 0.5) * w, rmse_data[name], w,
                  label=name, color=bar_colors[i], hatch=hatches[i],
                  edgecolor='white', linewidth=0.5)
    for bar in bars:
        h = bar.get_height()
        if h > 0.01:
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                    f'{h:.3f}', ha='center', va='bottom', fontsize=7.5)

ax.set_xlabel('Moneyness region')
ax.set_ylabel('RMSE (\\$)')
ax.set_xticks(x)
ax.set_xticklabels(regions)
ax.legend(loc='upper left', frameon=True, edgecolor='#cccccc', fancybox=False, fontsize=9.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(direction='in')

plt.tight_layout()
plt.savefig('comparison/regional_rmse_comparison.png', facecolor='white')
plt.close()
print("Plot 2 saved: comparison/regional_rmse_comparison.png")

print("\nAll plots saved to comparison/")