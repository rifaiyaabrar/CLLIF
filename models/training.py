from __future__ import division
import sys
sys.path.append('../LightNDF')
import torch
import torch.optim as optim
from torch.nn import functional as F
import os
from torch.utils.tensorboard import SummaryWriter
from glob import glob
import numpy as np
import time
from torchsummary import summary
import numpy as np 
from models.utils_logging import SimpleCSVLogger, GPUTimer, tensor_bytes, human_bytes, count_params #temp
# import GPUtil

"""
This implementation is adopted from following study. 
Chibane, Julian, and Gerard Pons-Moll. 
"Neural unsigned distance fields for implicit function learning." 
Advances in Neural Information Processing Systems 33 (2020): 21638-21652.

"""
def convertSecs(sec):
    seconds = int(sec % 60)
    minutes = int((sec / 60) % 60)
    hours = int((sec / (60 * 60)))
    return hours, minutes, seconds



class Trainer(object):

    def __init__(self, model, device, train_dataset, val_dataset, exp_name,gpu_index, optimizer='Adam', lr = 1e-4, threshold = 0.05, snr_db = 10.0):
        self.device = device
        if (not gpu_index == 'all'):
            # os.environ["CUDA_VISIBLE_DEVICES"] = '{0}'.format(self.GPU_INDEX)
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        self.model = model 
        self.model = torch.nn.DataParallel(self.model).to(device)
        self.snr_db = snr_db
        if torch.cuda.is_available():
            self.model.cuda()
        
        if optimizer == 'Adam':
            self.optimizer = optim.Adam(self.model.parameters(), lr= lr)
        if optimizer == 'Adadelta':
            self.optimizer = optim.Adadelta(self.model.parameters())
        if optimizer == 'RMSprop':
            self.optimizer = optim.RMSprop(self.model.parameters(), momentum=0.9)

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.exp_path = os.path.dirname(__file__) + '/experiments/{}/'.format( exp_name)
        self.checkpoint_path = self.exp_path + 'checkpoints/'.format( exp_name)
        if not os.path.exists(self.checkpoint_path):
            print(self.checkpoint_path)
            os.makedirs(self.checkpoint_path)
        self.writer = SummaryWriter(self.exp_path + 'summary'.format(exp_name))
        # ---- CSV logs for thesis ----
        self.train_log = SimpleCSVLogger(
            os.path.join(self.exp_path, "train_metrics.csv"),
            fieldnames=[
                "epoch","step","loss","ema_loss",
                "step_time_ms","fwd_bwd_time_ms",
                "gpu_mem_MB","max_gpu_mem_MB"
            ]
        )

        self.epoch_log = SimpleCSVLogger(
            os.path.join(self.exp_path, "epoch_metrics.csv"),
            fieldnames=[
                "epoch","train_loss_avg","val_loss",
                "epoch_time_s","max_gpu_mem_MB"
            ]
        )

        # GPU timer
        self.gpu_timer = GPUTimer(enabled=True)

        # one-time model size info
        total_p, trainable_p = count_params(self.model.module)
        with open(os.path.join(self.exp_path, "model_info.txt"), "w") as f:
            f.write(f"total_params={total_p}\ntrainable_params={trainable_p}\n")

        #------------------ logs end
        self.val_min = None
        self.best_val = float("inf")   # for best.tar saving
        self.max_dist = threshold

        # ---- text log for transmission + inference ----  Temp
        self.run_log_path = os.path.join(self.exp_path, "run_metrics.txt")
        with open(self.run_log_path, "a") as f:
            f.write(f"\n==== NEW RUN @ {time.strftime('%Y-%m-%d %H:%M:%S')} ====\n")

    def train_step(self, batch):
        self.model.train()
        self.optimizer.zero_grad()

        loss = self.compute_loss(batch)
        loss.backward()

        # ---- DEBUG: gradient norm (prints sometimes) ----
        if torch.rand(1).item() < 0.02:
            total_norm = 0.0
            for p in self.model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2).item()
                    total_norm += param_norm ** 2
            total_norm = total_norm ** 0.5
            print("grad_norm:", total_norm)

        self.optimizer.step()
        return float(loss.item())


    def _append_runlog(self, msg: str):
        with open(self.run_log_path, "a") as f:
            f.write(msg.rstrip() + "\n")

    def _measure_inference_ms(self, batch, snr_db= None, repeats=5):
        """
        Measures forward-only inference time (encoder+decoder) in ms.
        Uses one batch. No backward. CUDA-synced.
        """
        if snr_db is None:
         snr_db = self.snr_db    

        self.model.eval()
        device = self.device

        with torch.no_grad():
            inputs = batch["inputs"].to(device)
            p = batch["grid_coords"].to(device)

      
            RES = inputs.shape[-1]
            p = (p / (RES - 1)) * 2.0 - 1.0
            p = torch.clamp(p, -1.0, 1.0)

            # warm-up
            _ = self.model(p, inputs, snr_db=snr_db)
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(int(repeats)):
                _ = self.model(p, inputs, snr_db=snr_db)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()

        ms = (t1 - t0) * 1000.0 / float(repeats)
        self.model.train()
        return ms

    def compute_loss(self, batch):
        device = self.device
        p = batch["grid_coords"].to(device)     # (B,N,3)
        df_gt = batch["df"].to(device)          # (B,N) or (B,N,1)
        inputs = batch["inputs"].to(device)     # (B,1,res,res,res) or (B,res,res,res)
        #temp
        if not hasattr(self, "_printed_inputs_shape"):
            self._printed_inputs_shape = True
            print("[DEBUG] inputs.shape =", tuple(inputs.shape), "dtype=", inputs.dtype, "min/max=", float(inputs.min()), float(inputs.max()))
        
        if not hasattr(self, "_printed_df_stats"):
            self._printed_df_stats = True
            print("df_gt min/max/mean:", float(df_gt.min()), float(df_gt.max()), float(df_gt.mean()))

       
        RES = inputs.shape[-1]  # assumes cubic, e.g. 128
        p = (p / (RES - 1)) * 2.0 - 1.0
        p = torch.clamp(p, -1.0, 1.0)
       
        snr_db = self.snr_db
        df_pred = self.model(p, inputs, snr_db=snr_db)

        # --- force shapes: (B,N) ---
        if df_pred.dim() == 3 and df_pred.shape[-1] == 1:
            df_pred = df_pred[..., 0]
        if df_gt.dim() == 3 and df_gt.shape[-1] == 1:
            df_gt = df_gt[..., 0]

        # occasional debug
        if torch.rand(1).item() < 0.01:
            with torch.no_grad():
                print("df_pred range:", df_pred.min().item(), df_pred.max().item(), "mean:", df_pred.mean().item())
                print("df_gt  range:", df_gt.min().item(), df_gt.max().item(), "mean:", df_gt.mean().item())
                print("inputs occ mean:", float(inputs.mean()))

        

      
        df_pred = torch.clamp(df_pred, max=self.max_dist)
        df_pred = self.max_dist * torch.tanh(df_pred / self.max_dist)
        df_gt   = torch.clamp(df_gt,   max=self.max_dist)
        loss = torch.abs(df_pred - df_gt).mean()
        return loss



  


    def train_model(self, epochs):
        train_data_loader = self.train_dataset.get_loader()
        start, training_time = self.load_checkpoint()
        iteration_start_time = time.time()

        Loss_list = []

        # EMA tracking
        ema_loss = None
        ema_alpha = 0.98

      

        for epoch in range(start, epochs):  #temp
            sum_loss = 0.0
            print('**********************************\n')
            print(f'Start epoch {epoch}')
            print('\n**********************************')

            # ---- epoch timer ----
            epoch_t0 = time.perf_counter()

            for step, batch in enumerate(train_data_loader):
                # ---- step wall-clock timer ----
                step_t0 = time.perf_counter()

                iteration_duration = time.time() - iteration_start_time

                # checkpoint + validation every 30 minutes
                if iteration_duration > 30 * 30:
                    training_time += iteration_duration
                    iteration_start_time = time.time()

                    self.save_checkpoint(epoch, training_time)

                    # safe even if val missing 
                    val_loss = self.compute_val_loss()

                    # --- Save BEST checkpoint ---
                    if val_loss < self.best_val:
                        self.best_val = float(val_loss)
                        self.save_best_checkpoint(epoch, training_time, val_loss)
                        print(f"✅ Saved BEST checkpoint: val={val_loss:.6f}")

                    if self.val_min is None:
                        self.val_min = val_loss

                    if val_loss < self.val_min:
                        self.val_min = val_loss
                        for path in glob(self.exp_path + 'val_min=*'):
                            os.remove(path)
                        np.save(self.exp_path + f'val_min={epoch}', [epoch, val_loss])

                    self.writer.add_scalar('val/loss_batch_avg', val_loss, epoch)

                # -------------------------
                # optimize model (timed)
                # -------------------------
                # GPU timing around forward+backward+step
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                self.gpu_timer.start()
                
                # -----------------------------------
                # TRANSMISSION COST LOG (once / epoch)       
                # -----------------------------------
                if step == 0:
                    xb = batch["inputs"].to(self.device)

                    # -----------------------------
                    # Transmission bytes (whats send)
                    # -----------------------------
                    with torch.no_grad():
                        tx_bytes_f32, shapes = self.model.module.transmission_bytes(xb, quant_bits=32)
                        tx_bytes_i8, _      = self.model.module.transmission_bytes(xb, quant_bits=8)

                    # -----------------------------
                    # Forward-only inference time (ms)
                    # -----------------------------
                    infer_ms = self._measure_inference_ms(batch, snr_db=self.snr_db, repeats=5)

                    # -----------------------------
                    # Write ONE consolidated log line
                    # -----------------------------
                    self._append_runlog(
                        f"[E{epoch:03d}] "
                        f"TX(f32)={tx_bytes_f32/(1024**2):.3f}MB "
                        f"TX(int8)={tx_bytes_i8/(1024**2):.3f}MB "
                        f"shapes={shapes} "
                        f"infer_ms={infer_ms:.3f}"
                    )



                loss = self.train_step(batch)  

                fwd_bwd_ms = self.gpu_timer.end_ms()  # ms (or None if no CUDA)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                step_ms = (time.perf_counter() - step_t0) * 1000.0

                sum_loss += float(loss)

                # EMA update
                if ema_loss is None:
                    ema_loss = float(loss)
                else:
                    ema_loss = ema_alpha * ema_loss + (1.0 - ema_alpha) * float(loss)

                # prints
                if step % 10 == 0:
                    print(f"step {step:04d} | loss={loss:.3f} | ema={ema_loss:.3f}")

                # tensorboard per-step
                global_step = epoch * len(train_data_loader) + step
                self.writer.add_scalar('train/loss_step', float(loss), global_step)
                self.writer.add_scalar('train/ema_loss_step', float(ema_loss), global_step)

                # -------------------------
                # CSV logging (every 10 steps)
                # -------------------------
                if step % 10 == 0:
                    gpu_mem = -1.0
                    max_gpu_mem = -1.0
                    if torch.cuda.is_available():
                        gpu_mem = torch.cuda.memory_allocated() / (1024**2)
                        max_gpu_mem = torch.cuda.max_memory_allocated() / (1024**2)

                    self.train_log.log({
                        "epoch": epoch,
                        "step": step,
                        "loss": float(loss),
                        "ema_loss": float(ema_loss),
                        "step_time_ms": float(step_ms),
                        "fwd_bwd_time_ms": float(fwd_bwd_ms) if fwd_bwd_ms is not None else -1.0,
                        "gpu_mem_MB": float(gpu_mem),
                        "max_gpu_mem_MB": float(max_gpu_mem),
                    })

                # store (optional)
                Loss_list.append(float(loss))

            # =====================================================
            # END-OF-EPOCH CHECKPOINT + VALIDATION
            # =====================================================

            # save a checkpoint at the end of every epoch
            self.save_checkpoint(epoch, training_time)

            # Run validation once per epoch (safe if val missing)
            val_loss = self.compute_val_loss()
            self.writer.add_scalar('val/loss_epoch_avg', val_loss, epoch)

            # Save BEST model at epoch boundary
            if val_loss < self.best_val:
                self.best_val = float(val_loss)
                self.save_best_checkpoint(epoch, training_time, val_loss)
                print(f"✅ Saved BEST checkpoint (epoch end): val={val_loss:.6f}")

            # epoch-level logs (tensorboard)
            self.writer.add_scalar('train/loss_last_batch', float(loss), epoch)
            self.writer.add_scalar('train/loss_batch_avg', float(sum_loss) / max(1, len(train_data_loader)), epoch)

            # -------------------------
            # epoch-level CSV logging
            # -------------------------
            epoch_time_s = time.perf_counter() - epoch_t0
            max_gpu_mem = -1.0
            if torch.cuda.is_available():
                max_gpu_mem = torch.cuda.max_memory_allocated() / (1024**2)

            self.epoch_log.log({
                "epoch": epoch,
                "train_loss_avg": float(sum_loss) / max(1, len(train_data_loader)),
                "val_loss": float(val_loss),
                "epoch_time_s": float(epoch_time_s),
                "max_gpu_mem_MB": float(max_gpu_mem),
            })
            
          
            self._append_runlog(
                f"[E{epoch:03d}] "
                f"train_avg={float(sum_loss)/max(1,len(train_data_loader)):.6f} "
                f"val={float(val_loss):.6f} "
                f"epoch_time_s={epoch_time_s:.2f} "
                f"max_gpu_mem_MB={max_gpu_mem:.1f}"
            )



        np.save(os.path.join(self.exp_path, "loss_curve.npy"), np.array(Loss_list, dtype=np.float32))
    
    def save_checkpoint(self, epoch, training_time):
        path = self.checkpoint_path + 'checkpoint_{}h_{}m_{}s_{}.tar'.format(*[*convertSecs(training_time),training_time])
        if not os.path.exists(path):
            torch.save({ #'state': torch.cuda.get_rng_state_all(),
                        'training_time': training_time ,'epoch':epoch,
                        'model_state_dict': self.model.module.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict()}, path)


    def save_best_checkpoint(self, epoch, training_time, val_loss):
        best_path = os.path.join(self.checkpoint_path, "best.tar")
        torch.save({
            "training_time": training_time,
            "epoch": epoch,
            "val_loss": float(val_loss),
            "model_state_dict": self.model.module.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, best_path)

   

    def load_checkpoint(self):
        ckpts = glob(os.path.join(self.checkpoint_path, "*.tar"))
        if len(ckpts) == 0:
            print(f'No checkpoints found at {self.checkpoint_path}')
            return 0, 0


        valid = []
        for p in ckpts:
            name = os.path.basename(p)
            if name == "best.tar":
                continue
            if name.startswith("checkpoint_") and name.endswith(".tar"):
                valid.append(p)

        if len(valid) == 0:
            print(f'No valid time checkpoints found (only best.tar maybe) at {self.checkpoint_path}')
            # fallback: if best exists, load it
            best_path = os.path.join(self.checkpoint_path, "best.tar")
            if os.path.exists(best_path):
                print(f"Loaded BEST checkpoint from: {best_path}")
                ckpt = torch.load(best_path, map_location=self.device)
                self.model.module.load_state_dict(ckpt["model_state_dict"])
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                return int(ckpt.get("epoch", 0)), float(ckpt.get("training_time", 0.0))
            return 0, 0


        times = []
        for p in valid:
            stem = os.path.splitext(os.path.basename(p))[0]  # no .tar
            last = stem.split("_")[-1]  # training_time
            try:
                times.append(float(last))
            except:
                times.append(-1.0)

        best_i = int(np.argmax(np.array(times)))
        path = valid[best_i]

        print(f"Loaded checkpoint from: {path}")
        checkpoint = torch.load(path, map_location=self.device)
        self.model.module.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        epoch = int(checkpoint["epoch"])
        training_time = float(checkpoint["training_time"])
        return epoch, training_time


    def compute_val_loss(self):
        # If no val dataset, return inf (so it never becomes "best")
        if self.val_dataset is None or len(self.val_dataset) == 0:
            return float("inf")

        self.model.eval()

  
        if not hasattr(self, "val_data_iterator") or self.val_data_iterator is None:
            self.val_data_iterator = iter(self.val_dataset.get_loader(shuffle=True))

        sum_val_loss = 0.0
        num_batches = 15

        with torch.no_grad():
            for _ in range(num_batches):
                try:
                    val_batch = next(self.val_data_iterator)
                except StopIteration:
                    self.val_data_iterator = iter(self.val_dataset.get_loader(shuffle=True))
                    val_batch = next(self.val_data_iterator)
                except Exception as e:
                    # If a rare data error happens, recreate iterator and try once more
                    self.val_data_iterator = iter(self.val_dataset.get_loader(shuffle=True))
                    val_batch = next(self.val_data_iterator)

                val_loss = self.compute_loss(val_batch).item()
                sum_val_loss += float(val_loss)

        return sum_val_loss / float(num_batches)
