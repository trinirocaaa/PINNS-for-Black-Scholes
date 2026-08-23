import json
import csv

configs = [
    ("configs/sin_ntc500.json",  "evaluation/sin_ntc500/results_sin_ntc500.json"),
    ("configs/sin_ntc2000.json", "evaluation/sin_ntc2000/results_sin_ntc2000.json"),
    ("configs/sin_ntc3500.json", "evaluation/sin_ntc3500/results_sin_ntc3500.json"),
    ("configs/sin_ntc5000.json", "evaluation/sin_ntc5000/results_sin_ntc5000.json"),
]

print(f"{'N_tc':<8} {'RMSE':<10} {'MAE':<10} {'OTM':<10} {'ATM':<10} {'ITM':<10}")
print("-" * 58)

rows = []
for config_path, result_path in configs:
    with open(config_path) as f:
        config = json.load(f)
    with open(result_path) as f:
        r = json.load(f)
    print(f"{config['N_tc']:<8} {r['rmse']:<10.3f} {r['mae']:<10.3f} {r['rmse_otm']:<10.3f} {r['rmse_atm']:<10.3f} {r['rmse_itm']:<10.3f}")
    rows.append([config['N_tc'], r['rmse'], r['mae'], r['rmse_otm'], r['rmse_atm'], r['rmse_itm']])

with open("comparison/ntc_sensitivity.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["N_tc", "RMSE", "MAE", "OTM", "ATM", "ITM"])
    writer.writerows(rows)

print("\n✅ Saved to comparison/ntc_sensitivity.csv")