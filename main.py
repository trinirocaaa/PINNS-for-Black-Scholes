import json
from pinn import BlackScholesPINN
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="config.json")
args = parser.parse_args()

with open(args.config, "r") as f:
    config = json.load(f)

bs = BlackScholesPINN(config)
bs.train()
bs.export()
