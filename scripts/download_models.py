"""Pre-download the models of a config into the HF cache (run once on a node with internet).

    python scripts/download_models.py --config configs/full.yaml
Set HF_ENDPOINT=https://hf-mirror.com if huggingface.co is not reachable.
"""
import argparse, yaml
from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/full.yaml")
a = ap.parse_args()
conf = yaml.safe_load(open(a.config))
for name, m in conf["models"].items():
    p = snapshot_download(m["path"], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"])
    print(name, "->", p)
