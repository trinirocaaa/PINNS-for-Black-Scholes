# BlackScholesPINN

A Physics-Informed Neural Network (PINN) for solving the Black-Scholes PDE for European call option pricing. Includes activation function comparison, hyperparameter grid search, terminal condition sensitivity analysis, and a baseline MLP comparison.

---

## Project Structure

```
.
├── black_scholes.py                          # analytical BSM closed-form solution
├── data.py                                   # synthetic data and collocation point generation
├── loss.py                                   # PDE residual, terminal condition, and total loss
├── network_sin.py                            # PINN with sinusoidal activation
├── network_tanh.py                           # PINN with tanh activation
├── network_mlp.py                            # baseline MLP (sin activation, data loss only)
├── pinn.py                                   # BlackScholesPINN training class
├── mlp.py                                    # BaselineMLP training class
├── main.py                                   # entry point for PINN training
├── main_mlp.py                               # entry point for MLP training
├── configs/                                  # all model configs
├── models/                                   # saved model weights
├── evaluation/
│   └── evaluate.py                           # loads model, computes metrics, saves 8 plots
├── hyperparameter_tuning/
│   └── grid_search.py                        # grid search over lr, lambda_pde, lambda_tc
├── ntc_analysis/
│   └── run_ntc.py                            # N_tc sensitivity analysis
└── comparison/
    ├── compare.py                            # sin vs tanh comparison
    ├── compare_ntc.py                        # N_tc results table
    └── compare_mlp.py                        # PINN vs MLP comparison
```

---

## How to Use

Install dependencies:

```bash
pip install torch numpy matplotlib scipy
```

### Train a PINN

```bash
python main.py --config configs/sin_baseline.json
```

### Train the MLP baseline

```bash
python main_mlp.py --config configs/mlp_baseline.json
```

### Evaluate a model

```bash
python evaluation/evaluate.py --config configs/sin_final_v2.json
```

### Run hyperparameter grid search

```bash
python hyperparameter_tuning/grid_search.py --config configs/sin_baseline.json
```

### Run N_tc sensitivity analysis

```bash
python ntc_analysis/run_ntc.py
```

### Compare PINN vs MLP

```bash
python comparison/compare_mlp.py
```

---

## Config Fields

| Field | Description |
|---|---|
| `K` | strike price |
| `T` | maturity in years |
| `r` | risk-free rate |
| `sigma` | volatility |
| `N_data` | number of training data points |
| `N_colloc` | number of collocation points for PDE loss |
| `N_tc` | number of terminal condition supervision points |
| `bias` | constant offset added to training labels |
| `noise_variance` | std of Gaussian noise added to training labels |
| `epochs` | training epochs |
| `lr` | learning rate |
| `lambda_data` | data loss weight |
| `lambda_pde` | PDE loss weight |
| `lambda_tc` | terminal condition loss weight |
| `network` | `"sin"`, `"tanh"`, or `"mlp"` |
| `model_name` | used for output folder naming |
| `model_path` | path to save model weights |

---

## Black-Scholes PDE

The PINN enforces the following PDE (calendar time convention, t=0 is today):

```
dC/dt + 0.5 * sigma^2 * S^2 * d^2C/dS^2 + r * S * dC/dS - r * C = 0
```

Terminal condition enforced at expiry (t = T):

```
C(S, T) = max(S - K, 0)
```

---

## Loss Function

```
L = lambda_data * L_data + lambda_pde * L_pde + lambda_tc * L_tc
```

The MLP uses only `L_data`. The PINN uses all three components.
