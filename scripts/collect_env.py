"""Record the hardware/software environment of the run into results/ENV.json."""
import json, os, platform, subprocess, sys
import torch, transformers
info = {
    "python": sys.version, "platform": platform.platform(),
    "torch": torch.__version__, "transformers": transformers.__version__,
    "cuda_available": torch.cuda.is_available(),
    "cuda_version": torch.version.cuda,
    "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    "cpu": platform.processor(), "n_cpu": os.cpu_count(),
}
try:
    info["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                         "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
except FileNotFoundError:
    pass
try:
    info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
except FileNotFoundError:
    pass
os.makedirs("results", exist_ok=True)
json.dump(info, open("results/ENV.json", "w"), indent=2)
print(json.dumps(info, indent=2))
