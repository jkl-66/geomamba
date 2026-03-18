import torch
import torch.nn as nn
import lightning as L
import numpy as np
from einops import rearrange, repeat
from src.data.geometry import GeometryProcessor
from src.models.geomamba import GeoMambaEncoder
from src.models.flow import FlowMatchingDecoder, PhysicsLoss

class GeoMambaFlow(L.LightningModule):
    def __init__(self, 
                 input_dim=4,   # rho, u, v, p
                 output_dim=4,  # rho, u, v, p
                 d_model=128, 
                 n_layers=4,
                 lr=1e-3,
                 lambda_phy=0.1,
                 stats=None):
        super().__init__()
        self.save_hyperparameters()
        
        # 1. Geometry Processor
        self.geometry = GeometryProcessor(p=8, n_dims=3) 
        
        # 2. Encoder
        self.encoder = GeoMambaEncoder(
            input_dim=input_dim, 
            d_model=d_model, 
            n_layers=n_layers
        )
        
        # 3. Decoder
        self.decoder = FlowMatchingDecoder(
            input_dim=d_model,
            hidden_dim=d_model * 2,
            output_dim=output_dim
        )
        
        # 4. Loss
        self.phy_loss = PhysicsLoss(lambda_phy=lambda_phy, stats=stats)
        
    def forward(self, coords, features, t):
        # 1. Sort and Compute Metric
        # Note: In production, sorting should be done in DataLoader. 
        # Here we do it on the fly for demonstration.
        sorted_coords, sorted_features, metric, indices = self.geometry.process_mesh(coords, features)
        
        # 2. Encode
        # Input to encoder is usually the features (which might include coords)
        # We assume sorted_features contains everything needed.
        latent = self.encoder(sorted_features, metric)
        
        return latent, sorted_coords, indices

    def training_step(self, batch, batch_idx):
        if batch_idx == 0:
            print(f"[Rank {self.trainer.global_rank}] Entering training_step batch 0")
        
        loss_dict = self._shared_step(batch)
        
        # Logging
        self.log("train/loss", loss_dict["loss"], prog_bar=True, sync_dist=True)
        self.log("train/mse", loss_dict["mse"], prog_bar=True, sync_dist=True)
        self.log("train/phy", loss_dict["phy"], prog_bar=True, sync_dist=True)
        
        # Debug print for first few steps
        if batch_idx % 10 == 0 and self.trainer.global_rank == 0:
            print(f"Epoch {self.current_epoch} Step {batch_idx}: Loss={loss_dict['loss'].item():.4f}")
        
        return loss_dict["loss"]

    def validation_step(self, batch, batch_idx):
        if batch_idx == 0:
            print(f"[Rank {self.trainer.global_rank}] Entering validation_step batch 0")
            
        loss_dict = self._shared_step(batch)
        
        # Logging with sync_dist=True for DDP stability
        self.log("val/loss", loss_dict["loss"], prog_bar=True, sync_dist=True)
        self.log("val/mse", loss_dict["mse"], sync_dist=True)
        self.log("val/phy", loss_dict["phy"], sync_dist=True)
        
        return loss_dict["loss"]

    def test_step(self, batch, batch_idx):
        loss_dict = self._shared_step(batch)
        
        # Logging with sync_dist=True for DDP stability
        self.log("test/loss", loss_dict["loss"], prog_bar=True, sync_dist=True)
        self.log("test/mse", loss_dict["mse"], sync_dist=True)
        self.log("test/phy", loss_dict["phy"], sync_dist=True)
        
        return loss_dict["loss"]

    def _shared_step(self, batch):
        # Handle different dataset types
        if len(batch) == 3:
            coords, features, target = batch
            # Process Geometry (Mesh/Point Cloud)
            sorted_coords, sorted_features, metric, indices = self.geometry.process_mesh(coords, features)
            # indices is a list of B tensors, stack them for gather
            indices_stacked = torch.stack(indices)
            B_t, N_t, C_t = target.shape
            indices_expanded = repeat(indices_stacked, 'b n -> b n c', c=C_t)
            sorted_target = torch.gather(target, 1, indices_expanded)
        else:
            # Grid data (e.g. PDEBench CFD)
            grid_input, grid_target = batch # [B, H, W, 4]
            B_g, H, W, C_g = grid_input.shape
            # Convert grid to sorted point cloud
            # Debug print inside _shared_step
            # print(f"DEBUG: Processing grid with shape {grid_input.shape}")
            # Use physical coordinates (0..1) to ensure gradients in PhysicsLoss are physically meaningful
            sorted_coords, sorted_features, metric, indices = self.geometry.process_grid(
                grid_input, 
                x_range=(0, 1), 
                y_range=(0, 1)
            )
            
            # 利用 einops.rearrange 展平网格目标并排序
            flat_target = rearrange(grid_target, 'b h w c -> b (h w) c')
            B_f, N_f, C_f = flat_target.shape
            # indices is a list of B tensors, stack them for gather
            indices_stacked = torch.stack(indices)
            indices_expanded = repeat(indices_stacked, 'b n -> b n c', c=C_f)
            sorted_target = torch.gather(flat_target, 1, indices_expanded)
        
        # 2. Encode Condition (GeoMamba)
        condition = self.encoder(sorted_features, metric)
        
        # 3. Flow Matching Setup
        B, N, _ = sorted_target.shape
        # 使用 einops.repeat 优雅地扩展时间步
        t = repeat(torch.rand(B, 1, device=self.device), 'b 1 -> b n 1', n=N)
        
        x_0 = torch.randn_like(sorted_target)
        x_1 = sorted_target
        x_t = t * x_1 + (1 - t) * x_0
        target_v = x_1 - x_0
        
        # 4. Predict Velocity
        pred_v = self.decoder(x_t, t, condition)
        
        # 5. Loss
        mse_loss = nn.functional.mse_loss(pred_v, target_v)
        
        # Physics Loss Calculation on Predicted State x_1
        # Recover predicted x_1 from x_t and pred_v
        # Formula: x_1 = x_t + (1 - t) * pred_v
        pred_x1 = x_t + (1 - t) * pred_v
        phy_loss = self.phy_loss(pred_x1, sorted_coords)
        
        total_loss = mse_loss + phy_loss
        
        return {
            "loss": total_loss,
            "mse": mse_loss,
            "phy": phy_loss
        }

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
        return [optimizer], [scheduler]
