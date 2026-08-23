import json
from data import generate_synthetic_data, generate_collocation_points
from loss import total_loss
import torch


class BlackScholesPINN:
    def __init__(self, config):
        self.config = config
        if config["network"] == "sin":
            from network_sin import PINN
        elif config["network"] == "etcnn":  
            from network_etcnn import PINN
        else:
            from network_tanh import PINN
        self.model = PINN()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config["lr"])
        self.S_data, self.t_data, self.C_data = generate_synthetic_data(config)

    def train(self):
        self.history = {"total": [], "data": [], "pde": [], "tc": []}
        S_colloc, t_colloc = generate_collocation_points(self.config)
        for epoch in range(self.config["epochs"]):
            self.optimizer.zero_grad()
            if epoch % 500 == 0:
                S_colloc, t_colloc = generate_collocation_points(self.config)
            loss, loss_data, loss_pde, loss_tc = total_loss(
                self.model,
                self.S_data, self.t_data, self.C_data,
                S_colloc, t_colloc,
                self.config["r"],
                self.config["sigma"],
                self.config
            )
            loss.backward()
            self.optimizer.step()
            self.history["total"].append(loss.item())
            self.history["data"].append(loss_data.item())
            self.history["pde"].append(loss_pde.item())
            self.history["tc"].append(loss_tc.item())
            if epoch % self.config["log_interval"] == 0:
                print(f"Epoch {epoch} | Total: {loss.item():.6f} | Data: {loss_data.item():.6f} | PDE: {loss_pde.item():.6f} | TC: {loss_tc.item():.6f}")

        import os
        model_name = self.config.get("model_name", "model")
        out_dir = f"evaluation/{model_name}"
        os.makedirs(out_dir, exist_ok=True)
        with open(f"{out_dir}/loss_history_{model_name}.json", "w") as f:
            json.dump(self.history, f)
        print(f"✅ Loss history saved to {out_dir}/loss_history_{model_name}.json")

    def export(self):
        torch.save(self.model.state_dict(), self.config.get("model_path", "model.pth"))
        print(f"✅ Model saved to {self.config.get('model_path', 'model.pth')}")

    def predict(self, S_eval, t_eval):
        with torch.no_grad():
            return self.model(S_eval, t_eval)