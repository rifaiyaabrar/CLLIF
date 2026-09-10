import sys
sys.path.append('../LightNDF')
import torch
import os
from glob import glob
import numpy as np
from torch.nn import functional as F
import time
# import GPUtil

"""
This implementation is adopted from following study. 
Chibane, Julian, and Gerard Pons-Moll. 
"Neural unsigned distance fields for implicit function learning." 
Advances in Neural Information Processing Systems 33 (2020): 21638-21652.

"""
def fps_numpy(points: np.ndarray, k: int, start_idx: int = None) -> np.ndarray:
    """
    Farthest Point Sampling (FPS) in numpy.
    points: (N,3)
    returns: (k,3) (or (N,3) if N<k)
    """
    N = int(points.shape[0])
    if N <= k:
        return points

    if start_idx is None:
        idx = np.random.randint(N)
    else:
        idx = int(start_idx) % N

    selected = np.empty((k,), dtype=np.int64)
    selected[0] = idx

    # squared distances to the selected set
    dist = np.sum((points - points[idx]) ** 2, axis=1)

    for i in range(1, k):
        idx = int(np.argmax(dist))
        selected[i] = idx
        d = np.sum((points - points[idx]) ** 2, axis=1)
        dist = np.minimum(dist, d)

    return points[selected]


class Generator(object):
    def __init__(self, model, exp_name, threshold = 0.05, checkpoint = None, device = torch.device("cuda"),  snr_db=10.0):
        self.model = torch.nn.DataParallel(model) 
        self.model = self.model.to(device)
        self.model.eval()
        self.snr_db = snr_db
        self.device = device
        self.checkpoint_path = os.path.dirname(__file__) + '/experiments/{}/checkpoints/'.format( exp_name)
        self.load_checkpoint(checkpoint)
        self.threshold = threshold


    def generate_point_cloud(self, data, num_steps = 10, num_points = 4096, filter_val = 0.01):  #1000000

        start = time.time()
        inputs = data['inputs'].to(self.device)




        for param in self.model.parameters():
            param.requires_grad = False

        sample_num = 200000
        # sample_num = 50000
        samples_cpu = np.zeros((0, 3))
        samples = (torch.rand(1, sample_num, 3, device=self.device).float() * 2.0 - 1.0)  # [-1, 1]
        samples.requires_grad = True

        snr_db = self.snr_db
        encoding = self.model.module.encoder(inputs, snr_db=snr_db) #temp     
          
        i = 0
        while len(samples_cpu) < num_points:
            print('iteration', i)

            for j in range(num_steps):
                print('refinement', j)

                df_pred = torch.clamp(self.model.module.decoder(samples, *encoding), max=self.threshold)


                df_pred.sum().backward()

                gradient = samples.grad.detach()


                gn = torch.linalg.norm(gradient, dim=2)
                print("grad_norm min/mean/max:", gn.min().item(), gn.mean().item(), gn.max().item())
                print("df_pred  min/mean/max:", df_pred.min().item(), df_pred.mean().item(), df_pred.max().item())
                print("samples  min/max:", samples.min().item(), samples.max().item())
                print("nan in grad?", torch.isnan(gradient).any().item(), "nan in samples?", torch.isnan(samples).any().item())

                #
                samples = samples.detach()
                df_pred = df_pred.detach()
                inputs = inputs.detach()
                
                step_dir = F.normalize(gradient, dim=2, eps=1e-6)
                samples = samples - step_dir * df_pred.reshape(-1,1)
                # after update
                if torch.isnan(samples).any() or torch.isinf(samples).any():
                    print("NaN/Inf appeared right after update!")



                # Keep samples in valid domain - temp
                samples = torch.clamp(samples, -1.0, 1.0)

                samples = samples.detach()
                samples.requires_grad = True


            print('finished refinement')

            if not i == 0:
                samples_cpu = np.vstack((samples_cpu, samples[df_pred < filter_val].detach().cpu().numpy()))

            samples = samples[df_pred < 0.05].unsqueeze(0)
            indices = torch.randint(samples.shape[1], (1, sample_num))
            samples = samples[[[0, ] * sample_num], indices]
            samples = samples + (self.threshold / 3) * torch.randn(samples.shape, device=self.device)
            if torch.isnan(samples).any() or torch.isinf(samples).any():
                print("NaN/Inf appeared after jitter!")
            samples = torch.clamp(samples, -1.0, 1.0)

            samples = samples.detach()
            samples.requires_grad = True

            i += 1
            print(samples_cpu.shape)

        duration = time.time() - start

        return samples_cpu, duration


    def load_checkpoint(self, checkpoint=None):
        checkpoints = glob(os.path.join(self.checkpoint_path, "*.tar"))

        if len(checkpoints) == 0:
            print(f'No checkpoints found at {self.checkpoint_path}')
            return 0, 0

        # 1) If explicitly passed a checkpoint name, load it
        if checkpoint is not None:
            path = os.path.join(self.checkpoint_path, f"{checkpoint}.tar")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Checkpoint not found: {path}")
            print(f"Loaded checkpoint from: {path}")
            ckpt = torch.load(path, map_location=self.device)
            self.model.module.load_state_dict(ckpt["model_state_dict"])
            return ckpt.get("epoch", 0), ckpt.get("training_time", 0)

        # 2) Prefer BEST if it exists
        best_path = os.path.join(self.checkpoint_path, "best.tar")
        if os.path.exists(best_path):
            print(f"Loaded BEST checkpoint from: {best_path}")
            ckpt = torch.load(best_path, map_location=self.device)
            self.model.module.load_state_dict(ckpt["model_state_dict"])
            return ckpt.get("epoch", 0), ckpt.get("training_time", 0)

        # 3) Otherwise load latest numeric checkpoint_*s_XXXX.tar
        # Extract the LAST numeric token before ".tar" safely
        numeric = []
        for p in checkpoints:
            name = os.path.splitext(os.path.basename(p))[0]  # no .tar
            last_token = name.split("_")[-1]
            try:
                t = float(last_token)
                numeric.append((t, p))
            except ValueError:
                # ignore non-numeric (like 'best')
                continue

        if len(numeric) == 0:
            raise RuntimeError(
                f"No numeric checkpoints found in {self.checkpoint_path}. "
                f"Either create best.tar or ensure checkpoint names end with a number."
            )

        numeric.sort(key=lambda x: x[0])
        path = numeric[-1][1]

        print(f"Loaded latest checkpoint from: {path}")
        ckpt = torch.load(path, map_location=self.device)
        self.model.module.load_state_dict(ckpt["model_state_dict"])
        return ckpt.get("epoch", 0), ckpt.get("training_time", 0)

def convertMillis(millis):
    seconds = int((millis / 1000) % 60)
    minutes = int((millis / (1000 * 60)) % 60)
    hours = int((millis / (1000 * 60 * 60)))
    return hours, minutes, seconds

def convertSecs(sec):
    seconds = int(sec % 60)
    minutes = int((sec / 60) % 60)
    hours = int((sec / (60 * 60)))
    return hours, minutes, seconds
