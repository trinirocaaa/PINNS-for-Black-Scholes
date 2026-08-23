import torch
import torch.autograd as autograd
import numpy as np

def pde_residual(model, S, t, r, sigma):
    C = model(S, t)
    dC_dt = autograd.grad(C, t, grad_outputs=torch.ones_like(C), create_graph=True, retain_graph=True)[0]
    dC_dS = autograd.grad(C, S, grad_outputs=torch.ones_like(C), create_graph=True, retain_graph=True)[0]
    d2C_dS2 = autograd.grad(dC_dS, S, grad_outputs=torch.ones_like(C), create_graph=True, retain_graph=True)[0]
    # BS PDE in calendar time: dC/dt + 0.5σ²S²d²C/dS² + rS·dC/dS - rC = 0
    return dC_dt + 0.5 * sigma**2 * S**2 * d2C_dS2 + r * S * dC_dS - r * C

def terminal_condition_loss(model, config):
    S_tc = torch.tensor(
        np.random.uniform(config["min_S"], config["max_S"], (config["N_tc"], 1)),
        dtype=torch.float32
    )
    # enforce payoff max(S-K, 0) at expiry t = T
    t_tc = torch.full_like(S_tc, config["T"])
    C_pred = model(S_tc, t_tc)
    C_payoff = torch.clamp(S_tc - config["K"], min=0)
    return torch.mean((C_pred - C_payoff) ** 2)

def total_loss(model, S_data, t_data, C_data, S_colloc, t_colloc, r, sigma, config):
    C_pred = model(S_data, t_data)
    loss_data = torch.mean((C_pred - C_data)**2)
    pde = pde_residual(model, S_colloc, t_colloc, r, sigma)
    loss_pde = torch.mean(pde**2)
    loss_tc = terminal_condition_loss(model, config)
    total = (config["lambda_data"] * loss_data +
             config["lambda_pde"]  * loss_pde  +
             config["lambda_tc"]   * loss_tc)
    return total, loss_data, loss_pde, loss_tc
