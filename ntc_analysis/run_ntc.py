import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import torch
import numpy as np
from pinn import BlackScholesPINN
from black_scholes import black_scholes_solution

# load best hyperparameters from grid search
with open("hyperparameter_tuning/config_best_sin_baseline.json") as f:
    best = json.load(f)

base_config = {
    "K":           best["K"],
    "T":           best["T"],
    "r":           best["r"],
    "sigma":       best["sigma"],
    "N_data":      best["N_data"],
    "min_S":       best["min_S"],
    "max_S":       best["max_S"],
    "bias":        best["bias"],
    "noise_variance": best["noise_variance"],
    "epochs":      8000,
    "lr":          best["lr"],
    "log_interval": 500,
    "lambda_data": best["lambda_data"],
    "lambda_pde":  best["lambda_pde"],
    "lambda_tc":   best["lambda_tc"],
    "N_colloc":    best["N_colloc"],
    "network":     "sin",
}

NTC_VALUES = [500, 2000, 3500, 5000]

# evaluation grid at t=0
S_eval = torch.linspace(base_config["min_S"], base_config["max_S"], 200).view(-1, 1)
t_eval = torch.zeros_like(S_eval)
S_np   = S_eval.numpy().flatten()
C_true = black_scholes_solution(S_np, base_config["K"], base_config["T"],
                                base_config["r"], base_config["sigma"])

otm_mask = S_np < base_config["K"]
atm_mask = (S_np >= base_config["K"] - 2) & (S_np <= base_config["K"] + 2)
itm_mask = S_np > base_config["K"]

# train and evaluate each N_tc
results = []

for ntc in NTC_VALUES:
    print(f"\n{'='*50}")
    print(f"Training N_tc = {ntc}")
    print(f"{'='*50}")

    config = base_config.copy()
    config["N_tc"]       = ntc
    config["model_name"] = f"sin_ntc{ntc}"
    config["model_path"] = f"models/sin_ntc{ntc}.pth"

    os.makedirs(f"evaluation/sin_ntc{ntc}", exist_ok=True)

    bs = BlackScholesPINN(config)
    bs.train()
    bs.export()

    with open(f"configs/sin_ntc{ntc}.json", "w") as f:
        json.dump(config, f, indent=2)

    model = bs.model
    model.eval()

    with torch.no_grad():
        C_pred = model(S_eval, t_eval).numpy().flatten()

    rmse     = float(np.sqrt(np.mean((C_pred - C_true) ** 2)))
    mae      = float(np.mean(np.abs(C_pred - C_true)))
    rmse_otm = float(np.sqrt(np.mean((C_pred[otm_mask] - C_true[otm_mask]) ** 2)))
    rmse_atm = float(np.sqrt(np.mean((C_pred[atm_mask] - C_true[atm_mask]) ** 2)))
    rmse_itm = float(np.sqrt(np.mean((C_pred[itm_mask] - C_true[itm_mask]) ** 2)))

    results.append({
        "N_tc":     ntc,
        "rmse":     rmse,
        "mae":      mae,
        "rmse_otm": rmse_otm,
        "rmse_atm": rmse_atm,
        "rmse_itm": rmse_itm,
    })

    print(f"  RMSE={rmse:.4f} | MAE={mae:.4f} | OTM={rmse_otm:.4f} | ATM={rmse_atm:.4f} | ITM={rmse_itm:.4f}")

# print comparison table
print(f"\n{'='*65}")
print(f"{'N_tc':<8} {'RMSE':<10} {'MAE':<10} {'OTM':<10} {'ATM':<10} {'ITM':<10}")
print(f"{'-'*65}")
for r in results:
    print(f"{r['N_tc']:<8} {r['rmse']:<10.4f} {r['mae']:<10.4f} {r['rmse_otm']:<10.4f} {r['rmse_atm']:<10.4f} {r['rmse_itm']:<10.4f}")
print(f"{'='*65}")

# save results
import csv
os.makedirs("ntc_analysis", exist_ok=True)
with open("ntc_analysis/ntc_results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["N_tc", "RMSE", "MAE", "RMSE_OTM", "RMSE_ATM", "RMSE_ITM"])
    for r in results:
        writer.writerow([r["N_tc"], r["rmse"], r["mae"], r["rmse_otm"], r["rmse_atm"], r["rmse_itm"]])

best_ntc = min(results, key=lambda x: x["rmse"])
print(f"\nBest N_tc = {best_ntc['N_tc']} with RMSE = {best_ntc['rmse']:.4f}")
print(f"Results saved to ntc_analysis/ntc_results.csv")
