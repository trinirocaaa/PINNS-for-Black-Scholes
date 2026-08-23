import json
import argparse
from mlp import BaselineMLP

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="configs/mlp_baseline.json")
args = parser.parse_args()

with open(args.config, "r") as f:
    config = json.load(f)

m = BaselineMLP(config)
m.train()
m.export()
