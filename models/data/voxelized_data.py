from __future__ import division

from torch.utils.data import Dataset
import os
import numpy as np
import torch
import traceback
import random
from zipfile import BadZipFile


class VoxelizedDataset(Dataset):
    def __init__(
        self,
        mode,
        res,
        pointcloud_samples,
        data_path,
        split_file,
        batch_size,
        num_sample_points,
        num_workers,
        sample_distribution,
        sample_sigmas,
        max_retries=25,
        allow_dummy_on_fail=True,
    ):
        self.sample_distribution = np.array(sample_distribution, dtype=np.float64)
        self.sample_sigmas = np.array(sample_sigmas, dtype=np.float64)

        if not np.isclose(np.sum(self.sample_distribution), 1.0):
            raise ValueError(f"sample_distribution must sum to 1. Got {self.sample_distribution.sum()}")

        if np.any(self.sample_distribution < 0):
            raise ValueError("sample_distribution has negative values.")

        if len(self.sample_distribution) != len(self.sample_sigmas):
            raise ValueError("sample_distribution and sample_sigmas length mismatch.")

        self.path = data_path
        self.split = np.load(split_file, allow_pickle=True)

        self.mode = mode
        self.data = self.split[mode]
        self.res = int(res)

        self.num_sample_points = int(num_sample_points)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.pointcloud_samples = int(pointcloud_samples)

        self.num_samples = np.rint(self.sample_distribution * self.num_sample_points).astype(np.int64)
        # Fix rounding mismatch if any
        diff = self.num_sample_points - int(self.num_samples.sum())
        if diff != 0:
            self.num_samples[0] += diff

        self.max_retries = int(max_retries)
        self.allow_dummy_on_fail = bool(allow_dummy_on_fail)

    def __len__(self):
        return len(self.data)

    # -----------------------------
    # Robust helpers
    # -----------------------------
    def _safe_npz_load(self, path: str):
        """
        Returns np.load object or None if corrupted/missing.
        Forces decompression to trigger CRC errors immediately.
        """
        try:
            z = np.load(path)
            # force-read to catch Bad CRC early
            for k in z.files:
                _ = z[k].shape
            return z
        except (FileNotFoundError, BadZipFile, OSError, ValueError):
            return None

    def _sigma_filename_candidates(self, sigma: float):
        """
        Your formatter wrote: boundary_{sigma}_samples.npz with sigma printed from python float.
        That can appear as:
          0.01, 0.02, 0.04
        but sometimes people save as:
          0.010000, 0.020000 etc.
        We'll try a few formats.
        """
        s = float(sigma)
        return [
            f"{s}",           # '0.01'
            f"{s:.2f}",       # '0.01'
            f"{s:.3f}",       # '0.010'
            f"{s:.4f}",       # '0.0100'
            f"{s:.6f}",       # '0.010000'
        ]

    def _load_voxel_input(self, sample_dir: str):
        voxel_path = os.path.join(
            sample_dir,
            f"voxelized_point_cloud_{self.res}res_{self.pointcloud_samples}points.npz",
        )
        z = self._safe_npz_load(voxel_path)
        if z is None:
            return None

        if "compressed_occupancies" not in z.files:
            return None

        bits = np.unpackbits(z["compressed_occupancies"])
        needed = self.res * self.res * self.res
        if bits.size < needed:
            # corrupted/short
            return None
        bits = bits[:needed]
        inp = bits.reshape((self.res,) * 3).astype(np.float32)
        return inp

    def _load_boundary_arrays(self, sample_dir: str, sigma: float):
        # Try multiple filename formats for sigma
        for name in self._sigma_filename_candidates(sigma):
            bpath = os.path.join(sample_dir, f"boundary_{name}_samples.npz")
            z = self._safe_npz_load(bpath)
            if z is None:
                continue

            # required keys
            if not all(k in z.files for k in ["points", "grid_coords", "df"]):
                continue

            pts = z["points"].astype(np.float32)
            coords = z["grid_coords"].astype(np.float32)
            df = z["df"].astype(np.float32)

            # sanity
            if len(pts) == 0 or len(coords) == 0 or len(df) == 0:
                continue
            if not (len(pts) == len(coords) == len(df)):
                continue

            return pts, coords, df

        return None  # couldn't load

    def _dummy_sample(self, path: str):
        """
        Last-resort fallback so training doesn't crash.
        Shapes must match what training expects.
        """
        # inputs: (res,res,res)
        inp = np.zeros((self.res, self.res, self.res), dtype=np.float32)

        if self.mode == "test":
            return {"inputs": inp, "path": path, "timestamp": None, "scale_m": None}

        # grid_coords expected by model in your code: (N,3)
        coords = np.zeros((self.num_sample_points, 3), dtype=np.float32)
        points = np.zeros((self.num_sample_points, 3), dtype=np.float32)
        # df: (N,) or (N,1) depending on training; you use (B,N) sometimes.
        df = np.ones((self.num_sample_points,), dtype=np.float32) * 0.1  # clamp distance

        return {
            "grid_coords": coords,
            "df": df,
            "points": points,
            "inputs": inp,
            "path": path,
            "timestamp": None,
            "scale_m": None
        }
    


    def _load_meta(self, sample_dir: str):
        mp = os.path.join(sample_dir, "meta.npz")
        z = self._safe_npz_load(mp)
        if z is None:
            return None, None, None

        ts = None
        if "timestamp" in z.files:
            ts = int(np.asarray(z["timestamp"]).reshape(-1)[0])

        scale_m = None
        if "scale_m" in z.files:
            scale_m = float(np.asarray(z["scale_m"]).reshape(-1)[0])

        centroid = None
        if "centroid" in z.files:
            centroid = np.asarray(z["centroid"], dtype=np.float32).reshape(3,)

        return ts, scale_m, centroid
    # -----------------------------
    # Main getitem with retry
    # -----------------------------
    def __getitem__(self, idx):
        # We will retry other indices if current is bad
        last_err = None

        for attempt in range(self.max_retries):
            try:
                path = self.data[idx]
                sample_dir = str(path)
                ts, scale_m, centroid = self._load_meta(sample_dir)

                inp = self._load_voxel_input(sample_dir)
                if inp is None:
                    raise RuntimeError("Voxel npz missing/corrupt")

                # if self.mode == "test":
                #     return {"inputs": inp, "path": sample_dir, "timestamp": ts, "scale_m": scale_m}
                if self.mode == "test":
                    return {"inputs": inp, "path": sample_dir, "timestamp": ts, "scale_m": scale_m, "centroid": centroid}

                # collect boundary samples for all sigmas
                pts_all = []
                coords_all = []
                df_all = []

                for i, num in enumerate(self.num_samples):
                    sigma = self.sample_sigmas[i]
                    loaded = self._load_boundary_arrays(sample_dir, sigma)
                    if loaded is None:
                        raise RuntimeError(f"Boundary npz missing/corrupt for sigma={sigma}")

                    b_pts, b_coords, b_df = loaded

                    # if boundary file has fewer points than requested, sample with replacement
                    if len(b_pts) < int(num):
                        subsample_idx = np.random.randint(0, len(b_pts), int(num))
                    else:
                        subsample_idx = np.random.randint(0, len(b_pts), int(num))

                    pts_all.append(b_pts[subsample_idx])
                    coords_all.append(b_coords[subsample_idx])
                    df_all.append(b_df[subsample_idx])

                points = np.concatenate(pts_all, axis=0)
                coords = np.concatenate(coords_all, axis=0)
                df = np.concatenate(df_all, axis=0)

                # Fix size mismatch safely (never assert-crash)
                n = points.shape[0]
                if n != self.num_sample_points:
                    if n > self.num_sample_points:
                        points = points[: self.num_sample_points]
                        coords = coords[: self.num_sample_points]
                        df = df[: self.num_sample_points]
                    else:
                        # pad by repeating
                        pad = self.num_sample_points - n
                        rep_idx = np.random.randint(0, n, pad) if n > 0 else np.zeros((pad,), dtype=np.int64)
                        points = np.concatenate([points, points[rep_idx]], axis=0) if n > 0 else np.zeros((self.num_sample_points, 3), dtype=np.float32)
                        coords = np.concatenate([coords, coords[rep_idx]], axis=0) if n > 0 else np.zeros((self.num_sample_points, 3), dtype=np.float32)
                        df = np.concatenate([df, df[rep_idx]], axis=0) if n > 0 else np.ones((self.num_sample_points,), dtype=np.float32) * 0.1

                return {
                    "grid_coords": np.array(coords, dtype=np.float32),
                    "df": np.array(df, dtype=np.float32),
                    "points": np.array(points, dtype=np.float32),
                    "inputs": np.array(inp, dtype=np.float32),
                    "path": sample_dir,
                    "timestamp": ts,
                    "scale_m": scale_m,
                    "centroid": centroid,
                }

            except Exception as e:
                last_err = e
                # Print once in a while to avoid huge spam
                if attempt == 0:
                    print(f"[Dataset] Bad sample at idx={idx}: {path if 'path' in locals() else 'unknown'}")
                    print(f"[Dataset] Reason: {repr(e)}")

                # choose a different idx and retry
                idx = random.randint(0, len(self.data) - 1)

        # If we got here, all retries failed
        if self.allow_dummy_on_fail:
            bad_path = self.data[idx] if len(self.data) > 0 else "unknown"
            print(f"[Dataset] WARNING: returning dummy sample after {self.max_retries} failures. last_err={repr(last_err)}")
            return self._dummy_sample(str(bad_path))

        # Otherwise, raise a controlled error
        raise RuntimeError(f"Dataset failed after {self.max_retries} retries. last_err={repr(last_err)}")

    def get_loader(self, shuffle=True):
        return torch.utils.data.DataLoader(
            self,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=shuffle,
            worker_init_fn=self.worker_init_fn,
            pin_memory=True,
            persistent_workers=(self.num_workers > 0),
        )

    def worker_init_fn(self, worker_id):
        # robust random seeding per worker
        base_seed = int.from_bytes(os.urandom(4), byteorder="big")
        np.random.seed(base_seed + worker_id)
        random.seed(base_seed + worker_id)
