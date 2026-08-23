import torch
import torch.nn as nn


class Sin(nn.Module):
    def forward(self, x):
        return torch.sin(x)


class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            Sin(),
            nn.Linear(64, 64),
            Sin(),
            nn.Linear(64, 1)
        )

    def forward(self, S, t):
        return self.net(torch.cat([S, t], dim=1))
