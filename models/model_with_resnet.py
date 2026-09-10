# local_model_multiscale_JSCC_resnet3d.py
# Multi-scale CLLIF + Deep JSCC over latent grids (z32/z16/z8)
# ***  RESNET-3D BACKBONE VARIANT  ***
#
# ══════════════════════════════════════════════════════════════════════════
#  CHANGE IN THIS FILE vs. the LightNDF-backbone version
# ══════════════════════════════════════════════════════════════════════════
#
#  The plain encoder backbone is replaced with a 3D ResNet backbone.
#
#    OLD (LightNDF backbone, plain convs):
#       conv_in(1→16) +BN+ReLU  →  pool
#       conv_0(16→32) +ReLU, conv_0_1(32→64) +BN+ReLU  →  pool
#       conv_1(64→64) +ReLU, conv_1_1(64→128) +BN+ReLU
#
#    NEW (ResNet3D backbone, residual blocks):
#       ResBlock3D(1→16)    @128³   →  pool
#       ResBlock3D(16→64)   @64³    →  pool
#       ResBlock3D(64→128)  @32³
#
#  Each two-conv stage becomes ONE residual block with a skip connection.
#  Output shape is UNCHANGED: (B, 128, 32, 32, 32) → feeds to_z32 as before.
#
#  WHY: the skip connection gives the gradient a direct path back through
#  each block, which improves training stability and allows deeper networks
#  without vanishing gradients.  Each block only has to learn a residual
#  correction rather than a full transformation.
#
#  EVERYTHING DOWNSTREAM IS UNTOUCHED:
#    to_z32, latent pyramid, occupancy masking, residual cross-scale coding,
#    JSCC bottleneck, SNR gate, power norm, AWGN, and the UDF decoder all
#    work exactly as before.  No other file needs to change.
#
#  NOTE: this is an architecture change → the model must be RETRAINED.
#        Existing checkpoints cannot be loaded into this backbone.
#
# ══════════════════════════════════════════════════════════════════════════
#
# ── Improvements carried over from the CLLIF version ───────────────────────
#
#  1. Bottleneck enc/dec
#       channel_enc: cz -> cz_tx  (cz_tx = cz // bottleneck_ratio, default 4)
#       channel_dec: cz_tx -> cz
#       The transmitted tensor is now half the original bandwidth.
#
#  2. Residual cross-scale coding
#       z8  is encoded fully.
#       z16 encodes only (z16 - upsample(z8_decoded)).
#       z32 encodes only (z32 - upsample(z16_decoded)).
#       Coarser scales already predict finer ones → residuals are low-entropy.
#
#  3. Occupancy-aware spatial masking
#       Empty voxel regions (avg-pool of occupancy < 0.05) are zeroed before
#       encoding.  Free bits are not wasted on empty space.
#
#  4. VQ bottleneck (opt-in, use_vq=False by default)
#       Discrete codebook on the transmitted (cz_tx) tensor.
#       If enabled, add   net.vq_loss   to your training loss.
#       Straight-through estimator keeps gradients flowing.
#
#  5. SNR-adaptive channel gate (use_snr_gate=True by default)
#       A small MLP maps snr_db -> per-channel sigmoid gate applied after enc.
#       At low SNR fewer channels survive; at high SNR all pass.
#       Learned automatically; no manual rate control needed.
#
# ── What did NOT change ────────────────────────────────────────────────────
#
#  • __init__ signature:  all original kwargs work unchanged.
#  • forward(p, x, snr_db)          – identical
#  • encoder(x, snr_db)             – identical return shape (z32, z16, z8)
#  • decoder(p, z32, z16, z8)       – identical
#  • encode_for_tx(x, quant_bits, snr_db) – identical return (bytes, shapes)
#  • transmission_bytes(x, quant_bits, snr_db) – identical
#  • train.py / training.py         – no changes needed
#  • generation_updated.py          – no changes needed
#  • generate_wmetrics.py           – no changes needed
#
# ── Only-if-vq training loop change ────────────────────────────────────────
#   If you enable use_vq=True, add net.vq_loss to your loss in training.py:
#       loss = recon_loss + self.model.module.vq_loss
#   It is 0.0 when use_vq=False so adding it is always safe.
#
# ── Typical usage ───────────────────────────────────────────────────────────
#   net = LightNDF_JSCC(cz=8, hidden_dim=128, snr_db_train=10.0)
#   df_pred = net(p, inputs, snr_db=10.0)

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═════════════════════════════════════════════════════════════════════════════
# *** NEW ***  3D Residual Block  (the ResNet backbone building block)
# ═════════════════════════════════════════════════════════════════════════════
class ResBlock3D(nn.Module):
    """
    A 3D residual block with a NARROW MIDDLE channel width.

        out = ReLU( BN(conv2(ReLU(BN(conv1(x))))) + shortcut(x) )

        conv1 : in_ch  → mid_ch   (3x3x3)
        conv2 : mid_ch → out_ch   (3x3x3)

    WHY a narrow middle:
      The original LightNDF backbone widens gradually (16→32→64, 64→64→128),
      passing through a narrow intermediate width.  A naive residual block
      using out_ch for BOTH convs would roughly DOUBLE the parameter count
      (3x3x3 convs at full width are expensive).  Keeping mid_ch matched to
      the original intermediate width preserves the lightweight design:
      backbone grows only ~4% instead of ~104%.

    The skip connection (`+ shortcut(x)`) gives the gradient a direct path
    back to the block input, so the network trains stably without vanishing
    gradients, and each block only learns a residual correction on top of x.

    If in_ch != out_ch the shortcut uses a 1x1x1 conv to match channels,
    which is required because the addition needs identical shapes.

    Spatial size is preserved (padding=1); downsampling is done by the
    MaxPool3d between blocks, exactly as in the original backbone.
    """

    def __init__(self, in_ch: int, mid_ch: int, out_ch: int):
        super().__init__()

        # main path: in → mid → out  (mirrors the original two-conv stages)
        self.conv1 = nn.Conv3d(in_ch,  mid_ch, kernel_size=3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm3d(mid_ch)
        self.conv2 = nn.Conv3d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm3d(out_ch)

        self.actvn = nn.ReLU(inplace=True)

        # skip path: identity when channels already match, else 1x1x1 projection
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm3d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)                       # shape-matched copy of x

        out = self.actvn(self.bn1(self.conv1(x)))         # conv → BN → ReLU
        out = self.bn2(self.conv2(out))                   # conv → BN  (no ReLU yet)

        out = out + identity                              # ← the residual skip
        out = self.actvn(out)                             # ReLU AFTER the addition
        return out


# ─────────────────────────────────────────────────────────────────────────────
# VQ Bottleneck  (improvement 4 — only instantiated when use_vq=True)
# ─────────────────────────────────────────────────────────────────────────────
class VQBottleneck(nn.Module):
    """
    Vector-quantised bottleneck with EMA codebook updates and
    straight-through estimator so gradients flow through z unchanged.

    self.loss is updated every forward() call.
    """
    def __init__(self, cz: int, n_codes: int = 512, commitment: float = 0.25):
        super().__init__()
        self.cz = cz
        self.commitment = commitment
        self.codebook = nn.Embedding(n_codes, cz)
        nn.init.uniform_(self.codebook.weight, -1.0 / n_codes, 1.0 / n_codes)
        # scalar loss stored here after each forward; add to total loss if use_vq=True
        self.loss = torch.tensor(0.0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, C, D, H, W)  →  z_q same shape"""
        B, C, D, H, W = z.shape
        flat = z.permute(0, 2, 3, 4, 1).reshape(-1, C)          # (N, C)

        # squared L2 distance to each codebook entry
        dist = (
            flat.pow(2).sum(1, keepdim=True)
            - 2.0 * flat @ self.codebook.weight.T
            + self.codebook.weight.pow(2).sum(1)
        )                                                          # (N, K)
        idx = dist.argmin(1)                                       # (N,)
        q = self.codebook(idx).reshape(B, D, H, W, C).permute(0, 4, 1, 2, 3)

        # straight-through: gradient passes through z, not through q
        z_q = z + (q - z).detach()

        self.loss = (
            F.mse_loss(q.detach(), z)                   # codebook loss
            + self.commitment * F.mse_loss(q, z.detach())  # commitment loss
        )
        return z_q


# ─────────────────────────────────────────────────────────────────────────────
# Main model
# ─────────────────────────────────────────────────────────────────────────────
class LightNDF_JSCC(nn.Module):
    """
    Multi-scale LightNDF with Deep-JSCC communication channel.

    Encoder  :  x (B,128,128,128) → z32, z16, z8
    JSCC     :  bottleneck enc → power-norm → AWGN → dec  (per scale)
    Residual :  z16/z32 carry only the residual vs. upsampled coarser scale
    Decoder  :  grid_sample at query p → MLP → UDF (B,N)
    """

    def __init__(
        self,
        # ── original args (all defaults preserved) ──
        hidden_dim: int = 128,
        cz: int = 8,
        use_xyz: bool = True,
        displacements_num: int = 1,
        use_jscc: bool = True,
        noise_off: bool = False,
        snr_db_train=10.0,
        inject_noise_in_eval: bool = True,
        channel_layers: int = 1,
        # ── new optional args (safe defaults = minimal risk) ──
        bottleneck_ratio: int = 2,       # transmitted channels = cz // bottleneck_ratio
        use_residual: bool = True,       # residual cross-scale coding
        use_occ_mask: bool = True,       # occupancy-aware spatial masking
        use_vq: bool = False,            # VQ bottleneck (adds net.vq_loss to training)
        vq_n_codes: int = 512,           # codebook size for VQ
        vq_commitment: float = 0.25,     # VQ commitment weight
        use_snr_gate: bool = True,       # SNR-adaptive channel gate
    ):
        super().__init__()

        # ── store flags ──
        self.cz = int(cz)
        self.use_xyz = bool(use_xyz)
        self.use_jscc = bool(use_jscc)
        self.noise_off = bool(noise_off)
        self.snr_db_train = snr_db_train
        self.inject_noise_in_eval = bool(inject_noise_in_eval)
        self.use_residual = bool(use_residual)
        self.use_occ_mask = bool(use_occ_mask)
        self.use_vq = bool(use_vq)
        self.use_snr_gate = bool(use_snr_gate)

        # transmitted channel width (improvement 1)
        self.cz_tx = max(1, self.cz // int(bottleneck_ratio))

        # VQ loss accumulator — always exists so training.py can safely do
        #   loss = recon_loss + self.model.module.vq_loss
        # even when use_vq=False (it stays 0.0)
        self.vq_loss = torch.tensor(0.0)

        # ══════════════════════════════════════════════════════════════════
        # *** CHANGED ***  Encoder backbone: 3D ResNet instead of plain convs
        # ══════════════════════════════════════════════════════════════════
        # OLD (LightNDF plain backbone) — kept here as a comment for reference:
        #   self.conv_in  = nn.Conv3d(1,   16,  3, padding=1)
        #   self.bn_in    = nn.BatchNorm3d(16)
        #   self.conv_0   = nn.Conv3d(16,  32,  3, padding=1)
        #   self.conv_0_1 = nn.Conv3d(32,  64,  3, padding=1)
        #   self.bn_0_1   = nn.BatchNorm3d(64)
        #   self.conv_1   = nn.Conv3d(64,  64,  3, padding=1)
        #   self.conv_1_1 = nn.Conv3d(64,  128, 3, padding=1)
        #   self.bn_1_1   = nn.BatchNorm3d(128)
        #
        # NEW: each two-conv stage becomes one residual block with a skip.
        # The middle width matches the original intermediate channels, which
        # keeps the parameter count almost identical (+4%, not +104%).
        # Output is still (B, 128, 32, 32, 32), so to_z32 is unchanged.
        #                     in,  mid, out
        self.res_in = ResBlock3D(1,   16,  16)   # @128³  1 →16→16   (was conv_in)
        self.res_0  = ResBlock3D(16,  32,  64)   # @64³  16→32→64    (was conv_0 + conv_0_1)
        self.res_1  = ResBlock3D(64,  64,  128)  # @32³  64→64→128   (was conv_1 + conv_1_1)

        self.actvn = nn.ReLU(inplace=True)
        self.pool  = nn.MaxPool3d(2)

        # project backbone features to cz channels at 32³
        self.to_z32 = nn.Conv3d(128, self.cz, kernel_size=1, bias=True)

        # multi-scale downsampling
        self.down_32_to_16 = nn.Sequential(
            nn.AvgPool3d(2),
            nn.Conv3d(self.cz, self.cz, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.down_16_to_8 = nn.Sequential(
            nn.AvgPool3d(2),
            nn.Conv3d(self.cz, self.cz, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # ── Improvement 1: Bottleneck channel enc/dec ─────────────────────
        # enc: cz  → cz_tx   (the TRANSMITTED tensor is narrower)
        # dec: cz_tx → cz    (receiver reconstructs full-width latent)
        def _make_enc(in_c: int, bot_c: int) -> nn.Sequential:
            layers: list = []
            cur = in_c
            for _ in range(max(1, channel_layers)):
                layers += [nn.Conv3d(cur, bot_c, kernel_size=1), nn.ReLU(inplace=True)]
                cur = bot_c
            # final 3×3 mixes spatial context before transmission
            layers += [nn.Conv3d(bot_c, bot_c, kernel_size=3, padding=1)]
            return nn.Sequential(*layers)

        def _make_dec(bot_c: int, out_c: int) -> nn.Sequential:
            layers: list = [
                nn.Conv3d(bot_c, bot_c, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            ]
            for _ in range(max(1, channel_layers) - 1):
                layers += [nn.Conv3d(bot_c, bot_c, kernel_size=1), nn.ReLU(inplace=True)]
            layers += [nn.Conv3d(bot_c, out_c, kernel_size=1)]
            return nn.Sequential(*layers)

        self.channel_enc32 = _make_enc(self.cz, self.cz_tx)
        self.channel_dec32 = _make_dec(self.cz_tx, self.cz)

        self.channel_enc16 = _make_enc(self.cz, self.cz_tx)
        self.channel_dec16 = _make_dec(self.cz_tx, self.cz)

        self.channel_enc8  = _make_enc(self.cz, self.cz_tx)
        self.channel_dec8  = _make_dec(self.cz_tx, self.cz)

        # ── Improvement 4: VQ bottlenecks (opt-in) ───────────────────────
        if self.use_vq:
            self.vq32 = VQBottleneck(self.cz_tx, vq_n_codes, vq_commitment)
            self.vq16 = VQBottleneck(self.cz_tx, vq_n_codes, vq_commitment)
            self.vq8  = VQBottleneck(self.cz_tx, vq_n_codes, vq_commitment)

        # ── Improvement 5: SNR-adaptive channel gate ──────────────────────
        # snr_db scalar → per-channel sigmoid weight on the cz_tx channels
        if self.use_snr_gate:
            self.snr_gate = nn.Sequential(
                nn.Linear(1, self.cz_tx * 2),
                nn.ReLU(inplace=True),
                nn.Linear(self.cz_tx * 2, self.cz_tx),
                nn.Sigmoid(),
            )

        # ── Decoder MLP (identical to original) ──────────────────────────
        in_feat = 3 * self.cz + (3 if self.use_xyz else 0)
        self.fc_0   = nn.Conv1d(in_feat, hidden_dim, 1)
        self.fc_1   = nn.Conv1d(hidden_dim, hidden_dim * 2, 1)
        self.fc_out = nn.Conv1d(hidden_dim * 2, 1, 1)

        # single zero-displacement (keep original behaviour)
        displacements = [[0.0, 0.0, 0.0]]
        assert len(displacements) == displacements_num
        self.register_buffer(
            "displacements",
            torch.tensor(displacements, dtype=torch.float32),
        )

    # ─────────────────────────────────────────────────────────────────────
    # JSCC static helpers
    # ─────────────────────────────────────────────────────────────────────
    @staticmethod
    def _power_normalize(z: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Normalise so mean signal power ≈ 1 per sample."""
        p = torch.mean(z * z, dim=(1, 2, 3, 4), keepdim=True)
        return z / torch.sqrt(p + eps)

    @staticmethod
    def _awgn(z: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
        """Add complex AWGN at the given SNR (dB); z is assumed unit-power."""
        if snr_db.dim() == 0:
            snr_db = snr_db.view(1)
        if snr_db.dim() == 1 and snr_db.shape[0] == 1 and z.shape[0] > 1:
            snr_db = snr_db.expand(z.shape[0])
        snr_lin   = torch.pow(10.0, snr_db / 10.0).view(-1, 1, 1, 1, 1)
        noise_std = torch.sqrt(1.0 / snr_lin)
        return z + torch.randn_like(z) * noise_std

    def _sample_snr_train(self, B: int, device) -> torch.Tensor:
        s = self.snr_db_train
        if isinstance(s, (tuple, list)) and len(s) == 2:
            lo, hi = float(s[0]), float(s[1])
            return (lo + (hi - lo) * torch.rand(B, device=device)).float()
        return torch.full((B,), float(s), device=device)

    def _resolve_snr(self, snr_db, B: int, device) -> torch.Tensor:
        """Always return a (B,) float tensor for snr_db."""
        if snr_db is None:
            return self._sample_snr_train(B, device)
        if torch.is_tensor(snr_db):
            return snr_db.to(device).float()
        return torch.tensor(snr_db, device=device, dtype=torch.float32).expand(B)

    # ─────────────────────────────────────────────────────────────────────
    # Improvement 3: occupancy mask at a given spatial scale
    # ─────────────────────────────────────────────────────────────────────
    def _occupancy_mask(self, x_1ch: torch.Tensor, scale: int) -> torch.Tensor:
        """
        x_1ch : (B, 1, 128, 128, 128) float occupancy
        Returns (B, 1, scale, scale, scale) binary float mask.
        Occupied if avg-pooled value > 0.05 — empirically robust for LiDAR.
        """
        k = 128 // scale
        m = F.avg_pool3d(x_1ch.float(), kernel_size=k, stride=k)
        return (m > 0.05).float()

    # ─────────────────────────────────────────────────────────────────────
    # Core JSCC pass  (improvements 1 + 4 + 5 integrated)
    # ─────────────────────────────────────────────────────────────────────
    def _maybe_jscc(
        self,
        z: torch.Tensor,
        enc: nn.Module,
        dec: nn.Module,
        vq=None,
        snr_db_t=None,      # already a (B,) tensor or None
    ) -> torch.Tensor:
        """
        z       : (B, cz, D, H, W)  – raw latent
        Returns   (B, cz, D, H, W)  – same shape after channel pass
        """
        if not self.use_jscc:
            return z   # hard bypass: no enc/dec/noise

        # ---- encode to bottleneck (cz → cz_tx) ----
        z_enc = enc(z)

        # ---- improvement 5: SNR-adaptive gate ----
        if self.use_snr_gate and snr_db_t is not None:
            gate = self.snr_gate(snr_db_t.unsqueeze(-1).float())  # (B, cz_tx)
            z_enc = z_enc * gate.view(gate.shape[0], gate.shape[1], 1, 1, 1)

        # ---- improvement 4: VQ ----
        if self.use_vq and vq is not None:
            z_enc = vq(z_enc)
            self.vq_loss = self.vq_loss + vq.loss

        # ---- power normalise ----
        z_enc = self._power_normalize(z_enc)

        # ---- AWGN noise ----
        do_noise = (self.training or self.inject_noise_in_eval) and (not self.noise_off)
        if do_noise:
            if snr_db_t is None:
                snr_db_t = self._sample_snr_train(z.shape[0], z.device)
            z_enc = self._awgn(z_enc, snr_db_t)

        # ---- decode (cz_tx → cz) ----
        return dec(z_enc)

    # ─────────────────────────────────────────────────────────────────────
    # Encoder
    # ─────────────────────────────────────────────────────────────────────
    def encoder(self, x: torch.Tensor, snr_db=None):
        """
        x      : (B, 128, 128, 128) or (B, 1, 128, 128, 128)
        snr_db : float | tensor (B,) | None
        Returns: (z32, z16, z8) each (B, cz, *, *, *)
        """
        if x.dim() == 4:
            x = x.unsqueeze(1)   # → (B, 1, 128, 128, 128)

        # ── backbone ──────────────────────────────────────────────────────
        # ══════════════════════════════════════════════════════════════════
        # *** CHANGED ***  ResNet backbone forward pass
        # ══════════════════════════════════════════════════════════════════
        # OLD:
        #   net = self.actvn(self.bn_in(self.conv_in(x)))
        #   net = self.pool(net)
        #   net = self.actvn(self.conv_0(net))
        #   net = self.actvn(self.bn_0_1(self.conv_0_1(net)))
        #   net = self.pool(net)
        #   net = self.actvn(self.conv_1(net))
        #   net = self.actvn(self.bn_1_1(self.conv_1_1(net)))
        net = self.res_in(x)                                 # (B, 16, 128, 128, 128)
        net = self.pool(net)                                 # (B, 16,  64,  64,  64)

        net = self.res_0(net)                                # (B, 64,  64,  64,  64)
        net = self.pool(net)                                 # (B, 64,  32,  32,  32)

        net = self.res_1(net)                                # (B, 128, 32,  32,  32)

        # raw multi-scale latents
        z32 = self.to_z32(net)          # (B, cz, 32, 32, 32)
        z16 = self.down_32_to_16(z32)   # (B, cz, 16, 16, 16)
        z8  = self.down_16_to_8(z16)    # (B, cz,  8,  8,  8)

        # reset VQ loss accumulator each forward pass
        self.vq_loss = torch.tensor(0.0, device=x.device)

        # resolve SNR once (shared across scales, consistent with original)
        snr_db_t = self._resolve_snr(snr_db, x.shape[0], x.device) if self.use_jscc else None

        # ── improvement 3: occupancy masks ────────────────────────────────
        if self.use_occ_mask:
            mask32 = self._occupancy_mask(x, 32)
            mask16 = self._occupancy_mask(x, 16)
            mask8  = self._occupancy_mask(x,  8)
        else:
            mask32 = mask16 = mask8 = 1.0

        # VQ modules (None when disabled)
        vq8  = self.vq8  if self.use_vq else None
        vq16 = self.vq16 if self.use_vq else None
        vq32 = self.vq32 if self.use_vq else None

        if self.use_residual:
            # ── improvement 2: residual cross-scale coding ────────────────
            # z8: encode fully
            z8_out = self._maybe_jscc(
                z8 * mask8, self.channel_enc8, self.channel_dec8,
                vq=vq8, snr_db_t=snr_db_t,
            )

            # z16: only the residual relative to upsampled z8_out
            z8_up = F.interpolate(z8_out, scale_factor=2, mode="trilinear", align_corners=False)
            z16_resid_out = self._maybe_jscc(
                (z16 - z8_up) * mask16, self.channel_enc16, self.channel_dec16,
                vq=vq16, snr_db_t=snr_db_t,
            )
            z16_out = z16_resid_out + z8_up           # reconstruct full z16

            # z32: only the residual relative to upsampled z16_out
            z16_up = F.interpolate(z16_out, scale_factor=2, mode="trilinear", align_corners=False)
            z32_resid_out = self._maybe_jscc(
                (z32 - z16_up) * mask32, self.channel_enc32, self.channel_dec32,
                vq=vq32, snr_db_t=snr_db_t,
            )
            z32_out = z32_resid_out + z16_up          # reconstruct full z32

        else:
            # original: independent per-scale encoding
            z8_out  = self._maybe_jscc(
                z8  * mask8,  self.channel_enc8,  self.channel_dec8,
                vq=vq8,  snr_db_t=snr_db_t,
            )
            z16_out = self._maybe_jscc(
                z16 * mask16, self.channel_enc16, self.channel_dec16,
                vq=vq16, snr_db_t=snr_db_t,
            )
            z32_out = self._maybe_jscc(
                z32 * mask32, self.channel_enc32, self.channel_dec32,
                vq=vq32, snr_db_t=snr_db_t,
            )

        return z32_out, z16_out, z8_out

    # ─────────────────────────────────────────────────────────────────────
    # encode_for_tx  — used by training.py for TX-cost logging
    # ─────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def encode_for_tx(self, x: torch.Tensor, quant_bits: int = 8, snr_db=None):
        """
        Returns the tensors that would be TRANSMITTED (after enc + power-norm).
        No noise, no decode.  Returns (tx_bytes, (shape32, shape16, shape8)).
        """
        if x.dim() == 4:
            x = x.unsqueeze(1)

        # ── *** CHANGED ***  ResNet backbone (mirrors encoder() above) ──
        net = self.res_in(x)     # (B, 16, 128, 128, 128)
        net = self.pool(net)     # (B, 16,  64,  64,  64)
        net = self.res_0(net)    # (B, 64,  64,  64,  64)
        net = self.pool(net)     # (B, 64,  32,  32,  32)
        net = self.res_1(net)    # (B, 128, 32,  32,  32)

        z32 = self.to_z32(net)
        z16 = self.down_32_to_16(z32)
        z8  = self.down_16_to_8(z16)

        # apply occupancy masks
        if self.use_occ_mask:
            z32 = z32 * self._occupancy_mask(x, 32)
            z16 = z16 * self._occupancy_mask(x, 16)
            z8  = z8  * self._occupancy_mask(x,  8)

        # encode + power-norm to get the TX tensors
        # residual coding is applied so shapes are consistent with training
        if self.use_residual:
            t8   = self._power_normalize(self.channel_enc8(z8))
            z8d  = self.channel_dec8(t8)
            z8u  = F.interpolate(z8d, scale_factor=2, mode="trilinear", align_corners=False)

            t16  = self._power_normalize(self.channel_enc16(z16 - z8u))
            z16d = self.channel_dec16(t16) + z8u
            z16u = F.interpolate(z16d, scale_factor=2, mode="trilinear", align_corners=False)

            t32  = self._power_normalize(self.channel_enc32(z32 - z16u))
        else:
            t8  = self._power_normalize(self.channel_enc8(z8))
            t16 = self._power_normalize(self.channel_enc16(z16))
            t32 = self._power_normalize(self.channel_enc32(z32))

        bytes_per_val = int(quant_bits) // 8
        tx_bytes = (t32.numel() + t16.numel() + t8.numel()) * bytes_per_val

        return tx_bytes, (t32.shape, t16.shape, t8.shape)

    # ─────────────────────────────────────────────────────────────────────
    # Decoder  (identical to original)
    # ─────────────────────────────────────────────────────────────────────
    def decoder(self, p: torch.Tensor, z32: torch.Tensor, z16: torch.Tensor, z8: torch.Tensor) -> torch.Tensor:
        """
        p   : (B, N, 3) in [-1, 1]
        z*  : (B, cz, D, H, W)
        Returns: (B, N) predicted UDF
        """
        B, N, _ = p.shape
        device = p.device

        # grid for grid_sample: (B, 1, 1, N, 3)
        grid = p.unsqueeze(1).unsqueeze(1)

        if self.displacements is not None:
            grid = torch.cat(
                [grid + d.to(device) for d in self.displacements], dim=2
            )  # (B, 1, n_disp, N, 3)

        # tri-linearly sample each scale
        f32 = F.grid_sample(z32, grid, align_corners=True)   # (B, cz, 1, n_disp, N)
        f16 = F.grid_sample(z16, grid, align_corners=True)
        f8  = F.grid_sample(z8,  grid, align_corners=True)

        def pack(feat: torch.Tensor) -> torch.Tensor:
            # (B, cz, 1, n_disp, N) → (B, cz * n_disp, N)
            return feat.squeeze(2).reshape(B, -1, N)

        feats = torch.cat([pack(f32), pack(f16), pack(f8)], dim=1)  # (B, 3*cz, N)

        if self.use_xyz:
            feats = torch.cat([feats, p.transpose(1, 2)], dim=1)    # (B, 3*cz+3, N)

        net = self.actvn(self.fc_0(feats))
        net = self.actvn(self.fc_1(net))
        net = self.fc_out(net).squeeze(1)                            # (B, N)

        # UDF is non-negative
        return torch.clamp(net, min=0.0)

    # ─────────────────────────────────────────────────────────────────────
    # forward  (identical signature to original)
    # ─────────────────────────────────────────────────────────────────────
    def forward(self, p: torch.Tensor, x: torch.Tensor, snr_db=None) -> torch.Tensor:
        """
        p      : (B, N, 3) in [-1, 1]    query points
        x      : (B, 128, 128, 128)       occupancy voxel grid
        snr_db : float | tensor (B,) | None

        Returns: (B, N) UDF predictions

        If use_vq=True, also add  net.vq_loss  to your training loss:
            loss = recon_loss + self.model.module.vq_loss
        """
        z32, z16, z8 = self.encoder(x, snr_db=snr_db)
        return self.decoder(p, z32, z16, z8)

    # ─────────────────────────────────────────────────────────────────────
    # transmission_bytes  (identical interface to original)
    # ─────────────────────────────────────────────────────────────────────
    def transmission_bytes(self, x: torch.Tensor, quant_bits: int = 8, snr_db=None):
        """Alias kept for backward compatibility with training.py logging."""
        return self.encode_for_tx(x, quant_bits=quant_bits, snr_db=snr_db)
