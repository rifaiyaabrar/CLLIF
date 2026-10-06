# import GPUtil
import models.model as model
import models.data.voxelized_data as voxelized_data
from models import training
import torch
import numpy as np
import configs.config_loader as cfg_loader
"""
This implementation is adopted from following study. 
Chibane, Julian, and Gerard Pons-Moll. 
"Neural unsigned distance fields for implicit function learning." 
Advances in Neural Information Processing Systems 33 (2020): 21638-21652.

"""
cfg = cfg_loader.get_config()
net = model.LightNDF_JSCC(
    cz=8,
    hidden_dim=128,
    snr_db_train=(0.0, 20.0), 
    #snr_db_train= cfg.snr_db,
    inject_noise_in_eval=True
) 

gpu = cfg.gpu if cfg.gpu != "auto" else "all"

train_dataset = voxelized_data.VoxelizedDataset('train',
                                          res=cfg.input_res,
                                          pointcloud_samples=cfg.num_points,
                                          data_path=cfg.data_dir,
                                          split_file=cfg.split_file,
                                          batch_size=cfg.batch_size,
                                          num_sample_points=cfg.num_sample_points_training,
                                          num_workers=8,
                                          sample_distribution=cfg.sample_ratio,
                                          sample_sigmas=cfg.sample_std_dev)


split = np.load(cfg.split_file, allow_pickle=True)
val_has_data = ('val' in split.files) and (len(split['val']) > 0)

val_dataset = None
if val_has_data:
    val_dataset = voxelized_data.VoxelizedDataset(
        'val',
        res=cfg.input_res,
        pointcloud_samples=cfg.num_points,
        data_path=cfg.data_dir,
        split_file=cfg.split_file,
        batch_size=cfg.batch_size,
        num_sample_points=cfg.num_sample_points_training,
        num_workers=8,
        sample_distribution=cfg.sample_ratio,
        sample_sigmas=cfg.sample_std_dev
    )
else:
    print("⚠️ No validation data found in split. Training will run without validation.")




trainer = training.Trainer(net,
                           torch.device("cuda"),
                           train_dataset,
                           val_dataset,
                           cfg.exp_name,
                           gpu_index= gpu,
                           optimizer=cfg.optimizer,
                           lr=cfg.lr, 
                           snr_db=cfg.snr_db)

trainer.train_model(cfg.num_epochs)
