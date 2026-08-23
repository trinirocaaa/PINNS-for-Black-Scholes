import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import json
from black_scholes import black_scholes_solution

matplotlib.use('Agg')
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

# load config
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="config.json")
args = parser.parse_args()

with open(args.config, "r") as f:
    config = json.load(f)

K          = config["K"]
T          = config["T"]
r          = config["r"]
sigma      = config["sigma"]
min_S      = config["min_S"]
max_S      = config["max_S"]
model_name = config.get("model_name", "model")
out_dir    = f"evaluation/{model_name}"
os.makedirs(out_dir, exist_ok=True)

# load model
if config["network"] == "sin":
    from network_sin import PINN
else:
    from network_tanh import PINN
model = PINN()
model.load_state_dict(torch.load(config["model_path"], map_location="cpu"))
model.eval()
print(f"Model loaded: {model_name}\n")

# evaluation grid at t=0
S_eval = torch.linspace(min_S, max_S, 200).view(-1, 1)
t_eval = torch.zeros_like(S_eval)

with torch.no_grad():
    C_pred = model(S_eval, t_eval).numpy().flatten()

S_np   = S_eval.numpy().flatten()
C_true = black_scholes_solution(S_np, K, T, r, sigma)

# overall metrics
rmse = np.sqrt(np.mean((C_pred - C_true) ** 2))
mae  = np.mean(np.abs(C_pred - C_true))

# regional breakdown by moneyness
otm_mask = S_np < K
atm_mask = (S_np >= K - 2) & (S_np <= K + 2)
itm_mask = S_np > K

rmse_otm = float(np.sqrt(np.mean((C_pred[otm_mask] - C_true[otm_mask]) ** 2)))
rmse_atm = float(np.sqrt(np.mean((C_pred[atm_mask] - C_true[atm_mask]) ** 2)))
rmse_itm = float(np.sqrt(np.mean((C_pred[itm_mask] - C_true[itm_mask]) ** 2)))
mae_otm  = float(np.mean(np.abs(C_pred[otm_mask] - C_true[otm_mask])))
mae_atm  = float(np.mean(np.abs(C_pred[atm_mask] - C_true[atm_mask])))
mae_itm  = float(np.mean(np.abs(C_pred[itm_mask] - C_true[itm_mask])))

# rmse at t = 0, 0.25, 0.5, 0.75
time_points  = [0.0, 0.25, 0.5, 0.75]
rmse_by_time = {}
for t_val in time_points:
    t_tensor = torch.full_like(S_eval, t_val)
    with torch.no_grad():
        C_t = model(S_eval, t_tensor).numpy().flatten()
    C_bsm_t = black_scholes_solution(S_np, K, T - t_val, r, sigma)
    rmse_by_time[t_val] = float(np.sqrt(np.mean((C_t - C_bsm_t) ** 2)))

# print results
print("=" * 45)
print("         OVERALL EVALUATION RESULTS")
print("=" * 45)
print(f"  Model : {model_name}")
print(f"  RMSE  : {rmse:.6f}")
print(f"  MAE   : {mae:.6f}")
print("=" * 45)
print(f"  OTM RMSE : {rmse_otm:.6f}  |  MAE : {mae_otm:.6f}")
print(f"  ATM RMSE : {rmse_atm:.6f}  |  MAE : {mae_atm:.6f}")
print(f"  ITM RMSE : {rmse_itm:.6f}  |  MAE : {mae_itm:.6f}")
print("=" * 45)
for t_val, rmse_t in rmse_by_time.items():
    print(f"  t = {t_val:.2f}  →  RMSE : {rmse_t:.6f}")
print("=" * 45)

# save results
results = {
    "model_name":   model_name,
    "rmse":         float(rmse),
    "mae":          float(mae),
    "rmse_otm":     rmse_otm,
    "rmse_atm":     rmse_atm,
    "rmse_itm":     rmse_itm,
    "mae_otm":      mae_otm,
    "mae_atm":      mae_atm,
    "mae_itm":      mae_itm,
    "rmse_by_time": rmse_by_time,
    "config":       config,
}
with open(f"{out_dir}/results_{model_name}.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to {out_dir}/results_{model_name}.json")


# plot 1: pinn vs bsm price
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(S_np, C_true, '-',  color='black',   linewidth=2,   label='BSM analytical')
ax.plot(S_np, C_pred, '--', color='#b2182b', linewidth=1.5, label='PINN prediction')
ax.axvline(x=K, color='#666666', linestyle=':', linewidth=0.7)
ax.text(K + 0.3, 1, r'$K = 20$', fontsize=10, color='#666666')
ax.set_xlabel('Stock price $S$ (\\$)')
ax.set_ylabel('Call option price $C$ (\\$)')
ax.legend(loc='upper left', frameon=True, edgecolor='#cccccc', fancybox=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(direction='in')
ax.text(0.05, 0.92, f'RMSE = {rmse:.4f}\nMAE  = {mae:.4f}',
        transform=ax.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', edgecolor='#cccccc', alpha=0.8))
plt.tight_layout()
plt.savefig(f'{out_dir}/plot1_pinn_vs_bsm_{model_name}.png', facecolor='white')
plt.close()
print(f"Plot 1 saved — pinn_vs_bsm")

# plot 2: absolute error
fig, ax = plt.subplots(figsize=(7, 4.5))
abs_error = np.abs(C_pred - C_true)
ax.plot(S_np, abs_error, color='#d95f02', linewidth=1.5)
ax.fill_between(S_np, abs_error, alpha=0.15, color='#d95f02')
ax.axhline(y=mae,  color='#b2182b', linestyle='--', linewidth=1, label=f'MAE = {mae:.3f}')
ax.axhline(y=rmse, color='black',   linestyle='--', linewidth=1, label=f'RMSE = {rmse:.3f}')
ax.axvline(x=K, color='#666666', linestyle=':', linewidth=0.7)
ax.text(K + 0.3, max(abs_error) * 0.9, r'$K = 20$', fontsize=10, color='#666666')
ax.set_xlabel('Stock price $S$ (\\$)')
ax.set_ylabel('Absolute error (\\$)')
ax.legend(frameon=True, edgecolor='#cccccc', fancybox=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(direction='in')
plt.tight_layout()
plt.savefig(f'{out_dir}/plot2_absolute_error_{model_name}.png', facecolor='white')
plt.close()
print(f"Plot 2 saved — absolute_error")

# plot 3: predicted vs true scatter
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(C_true, C_pred, alpha=0.4, s=10, color='#2166ac', label='Predictions')
perfect = [min(C_true), max(C_true)]
ax.plot(perfect, perfect, color='#b2182b', linewidth=1.5, linestyle='--', label='Perfect fit')
ax.set_xlabel('True BSM price (\\$)')
ax.set_ylabel('PINN predicted price (\\$)')
ax.legend(frameon=True, edgecolor='#cccccc', fancybox=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(direction='in')
ax.text(0.05, 0.92, f'RMSE = {rmse:.4f}\nMAE  = {mae:.4f}',
        transform=ax.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', edgecolor='#cccccc', alpha=0.8))
plt.tight_layout()
plt.savefig(f'{out_dir}/plot3_scatter_{model_name}.png', facecolor='white')
plt.close()
print(f"Plot 3 saved — scatter")

# plot 4: price surface across time points
fig, ax = plt.subplots(figsize=(7, 4.5))
colors_t = ['#b2182b', '#d6604d', '#2166ac', '#4393c3']
for t_val, col in zip(time_points, colors_t):
    t_tensor = torch.full_like(S_eval, t_val)
    with torch.no_grad():
        C_t = model(S_eval, t_tensor).numpy().flatten()
    C_bsm_t = black_scholes_solution(S_np, K, T - t_val, r, sigma)
    ax.plot(S_np, C_bsm_t, '-',  color=col, linewidth=1.2, alpha=0.4)
    ax.plot(S_np, C_t,     '--', color=col, linewidth=1.5, label=f'$t = {t_val}$')
ax.axvline(x=K, color='#666666', linestyle=':', linewidth=0.7)
ax.set_xlabel('Stock price $S$ (\\$)')
ax.set_ylabel('Call option price $C$ (\\$)')
ax.legend(frameon=True, edgecolor='#cccccc', fancybox=False, fontsize=10,
          title='PINN (dashed) vs BSM (solid)', title_fontsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(direction='in')
plt.tight_layout()
plt.savefig(f'{out_dir}/plot4_price_surface_{model_name}.png', facecolor='white')
plt.close()
print(f"Plot 4 saved — price_surface")

# plot 5: terminal condition check
fig, ax = plt.subplots(figsize=(7, 4.5))
C_payoff = np.maximum(S_np - K, 0)
ax.plot(S_np, C_payoff, '-',  color='#1a9641', linewidth=1.5, label=r'Payoff $\max(S-K,\,0)$')
ax.plot(S_np, C_true,   ':',  color='black',   linewidth=1.5, label='BSM price at $t=0$')
ax.plot(S_np, C_pred,   '--', color='#b2182b', linewidth=1.5, label='PINN prediction at $t=0$')
ax.axvline(x=K, color='#666666', linestyle=':', linewidth=0.7)
ax.text(K + 0.3, max(C_true) * 0.05, r'$K = 20$', fontsize=10, color='#666666')
ax.set_xlabel('Stock price $S$ (\\$)')
ax.set_ylabel('Option value (\\$)')
ax.legend(frameon=True, edgecolor='#cccccc', fancybox=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(direction='in')
plt.tight_layout()
plt.savefig(f'{out_dir}/plot5_terminal_condition_{model_name}.png', facecolor='white')
plt.close()
print(f"Plot 5 saved — terminal_condition")

# plot 6: rmse by time point
fig, ax = plt.subplots(figsize=(6, 4.5))
t_vals    = list(rmse_by_time.keys())
rmse_vals = list(rmse_by_time.values())
bars = ax.bar([f'$t = {t}$' for t in t_vals], rmse_vals, color='#2166ac', width=0.5)
ax.axhline(y=rmse, color='#b2182b', linestyle='--', linewidth=1,
           label=f'Overall RMSE = {rmse:.3f}')
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=10)
ax.set_xlabel('Time $t$')
ax.set_ylabel('RMSE (\\$)')
ax.legend(frameon=True, edgecolor='#cccccc', fancybox=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(direction='in')
plt.tight_layout()
plt.savefig(f'{out_dir}/plot6_rmse_by_time_{model_name}.png', facecolor='white')
plt.close()
print(f"Plot 6 saved — rmse_by_time")

# plot 7: relative error (%)
fig, ax = plt.subplots(figsize=(7, 4.5))
valid_mask     = C_true > 0.01
relative_error = np.abs(C_pred[valid_mask] - C_true[valid_mask]) / C_true[valid_mask] * 100
ax.plot(S_np[valid_mask], relative_error, color='#762a83', linewidth=1.5)
ax.fill_between(S_np[valid_mask], relative_error, alpha=0.15, color='#762a83')
ax.axvline(x=K, color='#666666', linestyle=':', linewidth=0.7)
ax.text(K + 0.3, max(relative_error) * 0.9, r'$K = 20$', fontsize=10, color='#666666')
ax.set_xlabel('Stock price $S$ (\\$)')
ax.set_ylabel('Relative error (\\%)')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(direction='in')
plt.tight_layout()
plt.savefig(f'{out_dir}/plot7_relative_error_{model_name}.png', facecolor='white')
plt.close()
print(f"Plot 7 saved — relative_error")

# plot 8: training loss curves (log scale)
with open(f"{out_dir}/loss_history_{model_name}.json", "r") as f:
    history = json.load(f)

epochs = list(range(len(history["total"])))

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
plot_cfg = [
    (axes[0, 0], history["total"], 'black',    'Total loss'),
    (axes[0, 1], history["data"],  '#2166ac',  'Data loss'),
    (axes[1, 0], history["pde"],   '#d95f02',  'PDE loss'),
    (axes[1, 1], history["tc"],    '#b2182b',  'Terminal condition loss'),
]
for ax, data, color, title in plot_cfg:
    ax.plot(epochs, data, color=color, linewidth=0.8)
    ax.set_yscale('log')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(title, fontsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(direction='in')
plt.tight_layout()
plt.savefig(f'{out_dir}/plot8_loss_curves_{model_name}.png', facecolor='white')
plt.close()
print(f"Plot 8 saved — loss_curves")

print(f"\nAll plots saved to {out_dir}/")
print(f"\nFinal Results — {model_name}:")
print(f"  RMSE : {rmse:.6f}  |  MAE : {mae:.6f}")
print(f"  OTM  : {rmse_otm:.6f}  |  ATM : {rmse_atm:.6f}  |  ITM : {rmse_itm:.6f}")
