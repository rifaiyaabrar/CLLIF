import sys
sys.path.append('../ndf-master')
from models.utils_logging import SimpleCSVLogger, GPUTimer
import models.model as model
import models.data.voxelized_data as voxelized_data
from models.generation_updated import Generator


import torch
import configs.config_loader as cfg_loader
import os
import trimesh
import numpy as np
from tqdm import tqdm

import h5py
from scipy.spatial import cKDTree
import time

def safe_item(x, default=None):
    """Convert torch/np scalars or 0-d arrays to python scalar safely."""
    try:
        if x is None:
            return default
        if hasattr(x, "item"):
            return x.item()
        return x
    except Exception:
        return default



# ----------------------------
# EDIT THIS: folder that contains test_01.h5 etc
# ----------------------------
# H5_DIR = "/4096_SHINECOMPAT_4RAD_DiffTEST_PERFRAME"
H5_DIR = "/4096_h5_norm_metas"


def chamfer_l2(a: np.ndarray, b: np.ndarray) -> float:
    """
    Chamfer-L2 (squared) distance:
      mean_{x in A} min_{y in B} ||x-y||^2  +  mean_{y in B} min_{x in A} ||y-x||^2
    """
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if len(a) == 0 or len(b) == 0:
        return float("inf")

    ta = cKDTree(a)
    tb = cKDTree(b)

    d_ab, _ = tb.query(a, k=1)  # for each a: nearest in b
    d_ba, _ = ta.query(b, k=1)  # for each b: nearest in a

    return float(np.mean(d_ab ** 2) + np.mean(d_ba ** 2))


def load_gt_from_h5(sample_id: str) -> np.ndarray:
    """
    sample_id example: 'test_01_000123'
    -> loads H5: 'test_01.h5' from H5_DIR
    -> loads frame index 123
    returns (4096,3) float32
    """
    prefix = sample_id.rsplit("_", 1)[0]           # 'test_01'
    frame_str = sample_id.rsplit("_", 1)[1]        # '000123'
    frame_idx = int(frame_str)

    h5_path = os.path.join(H5_DIR, f"{prefix}.h5")
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"GT H5 not found: {h5_path}")

    with h5py.File(h5_path, "r") as hf:
        if "data" not in hf:
            raise KeyError(f"'data' not found in {h5_path}. keys={list(hf.keys())}")
        data = hf["data"]
        if frame_idx < 0 or frame_idx >= data.shape[0]:
            raise IndexError(f"Frame idx out of range: {frame_idx} for {h5_path}, N={data.shape[0]}")
        gt = np.array(data[frame_idx], dtype=np.float32)


    gt = gt[np.isfinite(gt).all(axis=1)]
    return gt


cfg = cfg_loader.get_config()
device = torch.device("cuda")


net = model.LightNDF_JSCC(
        hidden_dim=128,
        cz=8,
        use_xyz=True,
        displacements_num=1,
        use_jscc=True,          
        noise_off=False,
        snr_db_train=10.0,
        inject_noise_in_eval=True,
        channel_layers=1,
) 

dataset = voxelized_data.VoxelizedDataset(
    'test',
    res=cfg.input_res,
    pointcloud_samples=cfg.num_points,
    data_path=cfg.data_dir,
    split_file=cfg.split_file,
    batch_size=1,
    num_sample_points=cfg.num_sample_points_generation,
    num_workers=8,
    sample_distribution=cfg.sample_ratio,
    sample_sigmas=cfg.sample_std_dev
)

gen = Generator(net, cfg.exp_name, device=device, snr_db=cfg.snr_db)

out_path = f"experiments_withmetrics/{cfg.exp_name}/evaluation/4/"

gen_log = SimpleCSVLogger(                                      
    os.path.join(out_path, "generation_metrics.csv"),
    fieldnames=[
        "sample_id","num_steps","target_points",
        "generated_points","duration_s",
        "gpu_max_mem_MB"
    ]
)
gpu_timer = GPUTimer(enabled=True) 


def gen_iterator(out_path, dataset, gen_p):
    global gen
    gen = gen_p

    os.makedirs(out_path, exist_ok=True)
    print(out_path)

    # metrics log
    log_path = os.path.join(out_path, "chamfer_log.txt")
    metrics = []  # list of dicts

    loader = dataset.get_loader(shuffle=True)

    for i, data in tqdm(enumerate(loader), total=len(dataset)):

        path = os.path.normpath(data['path'][0])
        sample_id = os.path.basename(path)         # e.g., test_01_000123
        split_name = os.path.basename(os.path.dirname(path))  # 'test'

 
        frame_idx = int(sample_id.rsplit("_", 1)[1])  # fallback if timestamp missing

        ts = frame_idx
        if "timestamp" in data:
            ts0 = safe_item(data["timestamp"][0], default=None)  # tensor -> python
            if ts0 is not None and int(ts0) >= 0:
                ts = int(ts0)

        scale_m = 1.0
        if "scale_m" in data:
            sc0 = safe_item(data["scale_m"][0], default=None)
            if sc0 is not None:
                scale_m = float(sc0)

        centroid = data["centroid"][0].detach().cpu().numpy().astype(np.float32)

        export_path = os.path.join(out_path, "generation", split_name, sample_id)
        if os.path.exists(export_path):
            print(f"Path exists - skip! {export_path}")
            continue
        os.makedirs(export_path, exist_ok=True)

        for num_steps in [5]:
            t0 = time.time()
          
            point_cloud, duration = gen.generate_point_cloud(data, num_steps)
            gpu_max = -1.0                                                      
            if torch.cuda.is_available():
                gpu_max = torch.cuda.max_memory_allocated() / (1024**2)

            sample_id = path.split(os.sep)[-1]

            gen_log.log({
                "sample_id": sample_id,
                "num_steps": int(num_steps),
                "target_points": int(cfg.num_sample_points_generation),
                "generated_points": int(len(point_cloud)),
                "duration_s": float(duration),
                "gpu_max_mem_MB": float(gpu_max),
            })                                                                    



            point_cloud = point_cloud[np.isfinite(point_cloud).all(axis=1)]

   
            outside = np.mean(np.any(np.abs(point_cloud) > 1.0, axis=1))
            print("outside_ratio:", outside)

            print(f" points generated are {len(point_cloud)} points")

            # Save NPZ
            np.savez(
                os.path.join(export_path, f"dense_point_cloud_{num_steps}.npz"),
                point_cloud=point_cloud,
                duration=duration
            )
            
            # Export OFF (mesh container, but no faces — some viewers hate OFF with no faces)
            mesh = trimesh.Trimesh(vertices=point_cloud, faces=[], process=False)
            mesh.export(os.path.join(export_path, f"dense_point_cloud_{num_steps}.off"))
            
  
            pc_m = point_cloud * scale_m + centroid  # meters
            pc = trimesh.points.PointCloud(pc_m)
            pc.export(os.path.join(export_path, f"{ts}.ply"))

            shine_dir = os.path.join(out_path, "shine_input", "pcd")
            os.makedirs(shine_dir, exist_ok=True)

            shine_ply = os.path.join(shine_dir, f"{ts}.ply")
            pc.export(shine_ply)

            # ----------------------------
            # Chamfer-L2 vs GT
            # ----------------------------
            try:
                gt = load_gt_from_h5(sample_id)  

                gen_pts = point_cloud
                gen_pts_eval = point_cloud  

                cd_l2 = chamfer_l2(gen_pts_eval, gt)

                row = {
                    "sample_id": sample_id,
                    "num_steps": int(num_steps),
                    "gen_n": int(len(gen_pts_eval)),
                    "gt_n": int(len(gt)),
                    "chamfer_l2": float(cd_l2),
                    "gen_time_s": float(duration),
                    "wall_time_s": float(time.time() - t0),
                }
                metrics.append(row)

                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(
                        f"{sample_id} | steps={num_steps} | "
                        f"gen_n={row['gen_n']} | gt_n={row['gt_n']} | "
                        f"CD_L2={row['chamfer_l2']:.8f} | "
                        f"gen_time={row['gen_time_s']:.3f}s\n"
                    )

                print(f"✅ Chamfer-L2: {cd_l2:.8f}")

            except Exception as e:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(f"{sample_id} | ERROR computing CD: {repr(e)}\n")
                print(f"⚠️ Chamfer failed for {sample_id}: {e}")

    # Save metrics array for later plotting
    if len(metrics) > 0:
        cd_vals = np.array([m["chamfer_l2"] for m in metrics], dtype=np.float32)
        summary_path = os.path.join(out_path, "chamfer_metrics.npz")
        np.savez_compressed(
            summary_path,
            chamfer_l2=cd_vals,
            sample_id=np.array([m["sample_id"] for m in metrics], dtype=str),
            num_steps=np.array([m["num_steps"] for m in metrics], dtype=np.int32),
            gen_n=np.array([m["gen_n"] for m in metrics], dtype=np.int32),
            gt_n=np.array([m["gt_n"] for m in metrics], dtype=np.int32),
        )

        with open(log_path, "a", encoding="utf-8") as f:
            f.write("\n==== SUMMARY ====\n")
            f.write(f"count={len(metrics)}\n")
            f.write(f"CD_L2 mean={float(cd_vals.mean()):.8f}\n")
            f.write(f"CD_L2 median={float(np.median(cd_vals)):.8f}\n")
            f.write(f"CD_L2 min={float(cd_vals.min()):.8f}\n")
            f.write(f"CD_L2 max={float(cd_vals.max()):.8f}\n")

        print("\n✅ Saved metrics:")
        print(" -", log_path)
        print(" -", summary_path)


gen_iterator(out_path, dataset, gen)
