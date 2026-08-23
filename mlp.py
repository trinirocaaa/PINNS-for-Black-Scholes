import json
import torch
from data import generate_synthetic_data
from network_mlp import MLP


class BaselineMLP:
    def __init__(self, config):
        self.config = config
        self.model = MLP()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config["lr"])
        self.S_data, self.t_data, self.C_data = generate_synthetic_data(config)

    def train(self):
        self.history = {"total": []}
        for epoch in range(self.config["epochs"]):
            self.optimizer.zero_grad()
            C_pred = self.model(self.S_data, self.t_data)
            loss = torch.mean((C_pred - self.C_data) ** 2)
            loss.backward()
            self.optimizer.step()
            self.history["total"].append(loss.item())
            if epoch % self.config["log_interval"] == 0:
                print(f"Epoch {epoch} | Loss: {loss.item():.6f}")

        import os
        model_name = self.config.get("model_name", "mlp")
        out_dir = f"evaluation/{model_name}"
        os.makedirs(out_dir, exist_ok=True)
        with open(f"{out_dir}/loss_history_{model_name}.json", "w") as f:
            json.dump(self.history, f)
        print(f"Loss history saved to {out_dir}/loss_history_{model_name}.json")

    def export(self):
        torch.save(self.model.state_dict(), self.config.get("model_path", "mlp.pth"))
        print(f"Model saved to {self.config.get('model_path', 'mlp.pth')}")

    def predict(self, S_eval, t_eval):
        with torch.no_grad():
            return self.model(S_eval, t_eval)
