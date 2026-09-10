import os, time, csv
import torch

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

class SimpleCSVLogger:
    def __init__(self, csv_path, fieldnames):
        self.csv_path = csv_path
        ensure_dir(os.path.dirname(csv_path))
        self.fieldnames = fieldnames
        self._init_file()

    def _init_file(self):
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=self.fieldnames)
                w.writeheader()

    def log(self, row: dict):
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fieldnames)
            w.writerow(row)

def count_params(model):
    return sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters() if p.requires_grad)

def tensor_bytes(t: torch.Tensor):
    return t.numel() * t.element_size()

def human_bytes(n):
    # small helper
    for unit in ["B","KB","MB","GB","TB"]:
        if n < 1024:
            return f"{n:.2f}{unit}"
        n /= 1024
    return f"{n:.2f}PB"

class GPUTimer:
    """Reliable GPU timing (uses cuda events)"""
    def __init__(self, enabled=True):
        self.enabled = enabled and torch.cuda.is_available()
        if self.enabled:
            self.start_evt = torch.cuda.Event(enable_timing=True)
            self.end_evt = torch.cuda.Event(enable_timing=True)

    def start(self):
        if self.enabled:
            torch.cuda.synchronize()
            self.start_evt.record()

    def end_ms(self):
        if not self.enabled:
            return None
        self.end_evt.record()
        torch.cuda.synchronize()
        return self.start_evt.elapsed_time(self.end_evt)  # ms
