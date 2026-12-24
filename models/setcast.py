"""SetCast: permutation-equivariant multivariate forecasting with a gated set mixer.

Notation: H = lookback length (seq_len), L = prediction length (pred_len),
C = number of sensor channels in the active set.

Normalization
  Layer 1, outside the model: per-variable standard scaler fitted on the training split only.
  Layer 2, inside the model: per-sample, per-channel reversible instance normalization (RevIN)
  without affine parameters, with standard deviation sqrt(var + 1e-5).

Architecture (all weights shared across channels, no weight indexed by channel or by C)
  1. Dual-domain shared temporal encoder.
     Global branch: rFFT of the normalized lookback, the K_in = max(1, min(k_in, H // 2 + 1))
     lowest frequency bins (real and imaginary parts concatenated), Linear + GELU + dropout
     to d_model.
     Local branch: 3-level orthonormal Haar transform (right-side replicate padding when a
     length is odd) giving three detail subbands and the coarsest approximation. Each subband
     has its own shared linear map, the four embeddings are concatenated and fused by
     Linear + GELU + dropout, and the result is added to the spectral embedding through a
     zero-initialized projection, so training starts from the spectral representation.
  2. Permutation-equivariant gated set mixer.
     The channel embeddings are summarized by the set mean and the set standard deviation
     (population, sqrt(var + 1e-5)) across the C channels. For every channel the concatenation
     [h_i, mean, std] drives a residual update delta_i and a sigmoid gate g_i:
         h_i <- h_i + dropout(g_i * delta_i).
     The residual projection is zero-initialized and the gate bias is -2.0, so the model starts
     from channel-independent behavior. The cost is linear in C.
  3. Spectral prediction head.
     Shared Linear to 2 * K_out values, interpreted as K_out complex coefficients, zero-padded
     to L // 2 + 1 bins and mapped back by irFFT, followed by inverse RevIN.

Training objective
  (1 - alpha) * time-domain MSE + alpha * frequency-domain MAE, alpha = 0.5, where the
  frequency term is the mean absolute difference between the rFFT of the prediction and the
  rFFT of the target along the forecast horizon. Validation, early stopping and lookback
  selection use validation MSE.

Ablations
  use_haar=False   : the Haar residual is multiplied by zero (the branch is still constructed,
                     so the module layout and random-number stream match the full model).
  bypass_mixer=True: the gated set mixer is skipped at inference (used for the w/o Set Mixer
                     evaluation on trained checkpoints).

Control variants (mixer_type)
  setcast    : the gated set mixer above (default).
  nomixer_ci : NoMixer-CI, a channel-independent model retrained without the mixer. The mixer
               layers are removed and the mixer is skipped in training and inference.
  self_only  : Self-only, the same gated residual as SetCast but driven only by the channel
               itself, with mixer input [h_i, h_i, 0] instead of [h_i, mean, std].
  star       : the mixer is replaced by the STAR aggregate-redistribute block of SOFTS on the
               same encoder and head. Each channel embedding is mapped to a core representation
               (Linear + GELU + Linear, core dimension d_model). During training one channel is
               sampled per core dimension from the softmax over channels (stochastic pooling),
               at inference the softmax-weighted sum over channels is used. The core is repeated
               for every channel, concatenated with h_i and mapped by Linear + GELU + Linear,
               and added as a residual h_i + dropout(STAR(h)_i). The STAR layers use the default
               PyTorch initialization.
  All variants construct the full SetCast modules first and then modify the mixer, so the
  encoder and head start from the same initialization as SetCast for the same seed.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

MIXER_TYPES = ("setcast", "nomixer_ci", "self_only", "star")


class SetCast(nn.Module):
    """SetCast forecaster. Input and output tensors have shape [B, T, C]."""

    name = "SetCast"

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        d_model: int = 128,
        k_in: int = 512,
        k_out: int = 512,
        dropout: float = 0.1,
        use_norm: bool = True,
        use_haar: bool = True,
        mixer_type: str = "setcast",
    ):
        super().__init__()
        if mixer_type not in MIXER_TYPES:
            raise ValueError(f"mixer_type must be one of {MIXER_TYPES}, got {mixer_type!r}")
        self.mixer_type = mixer_type
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.use_norm = bool(use_norm)
        self.d_model = int(d_model)
        self.dropout = float(dropout)
        self.use_haar = bool(use_haar)
        self.wave_levels = 3

        n_in = self.seq_len // 2 + 1
        n_out = self.pred_len // 2 + 1
        self.k_in = max(1, min(int(k_in), n_in))
        self.k_out = max(1, min(int(k_out), n_out))
        self.n_out = n_out

        d = self.d_model

        # Global spectral branch.
        self.temp_in = nn.Linear(2 * self.k_in, d)
        self.temp_act = nn.GELU()
        self.temp_drop = nn.Dropout(self.dropout)

        # Local Haar branch.
        length = self.seq_len + (self.seq_len % 2)
        lens = []
        cur = length
        for _ in range(self.wave_levels):
            if cur % 2 == 1:
                cur += 1
            cur = cur // 2
            lens.append(cur)
        self.detail_lens = lens
        self.approx_len = lens[-1]

        self.wave_detail = nn.ModuleList([nn.Linear(n, d) for n in self.detail_lens])
        self.wave_approx = nn.Linear(self.approx_len, d)
        self.wave_fuse = nn.Linear(d * (self.wave_levels + 1), d)
        self.wave_act = nn.GELU()
        self.wave_drop = nn.Dropout(self.dropout)
        self.wave_out = nn.Linear(d, d)
        nn.init.zeros_(self.wave_out.weight)
        nn.init.zeros_(self.wave_out.bias)

        # Gated set mixer.
        mix_in = 3 * d
        self.mix_delta = nn.Linear(mix_in, d)
        self.mix_gate = nn.Linear(mix_in, d)
        nn.init.zeros_(self.mix_delta.weight)
        nn.init.zeros_(self.mix_delta.bias)
        nn.init.zeros_(self.mix_gate.weight)
        nn.init.constant_(self.mix_gate.bias, -2.0)
        self.mix_drop = nn.Dropout(self.dropout)

        # Spectral prediction head.
        self.head = nn.Linear(d, 2 * self.k_out)

        # Control variants replace or remove the mixer after the full model is constructed.
        if mixer_type == "nomixer_ci":
            del self.mix_delta
            del self.mix_gate
            del self.mix_drop
        elif mixer_type == "star":
            del self.mix_delta
            del self.mix_gate
            self.mix_gen1 = nn.Linear(d, d)
            self.mix_gen2 = nn.Linear(d, d)
            self.mix_gen3 = nn.Linear(2 * d, d)
            self.mix_gen4 = nn.Linear(d, d)

    @classmethod
    def from_config(cls, configs, **overrides) -> "SetCast":
        """Build from any object with seq_len, pred_len and optional model attributes."""
        kwargs = dict(
            seq_len=configs.seq_len,
            pred_len=configs.pred_len,
            d_model=getattr(configs, "d_model", 128),
            k_in=getattr(configs, "k_in", 512),
            k_out=getattr(configs, "k_out", 512),
            dropout=getattr(configs, "dropout", 0.1),
            use_norm=getattr(configs, "use_norm", True),
            mixer_type=getattr(configs, "mixer_type", "setcast"),
        )
        kwargs.update(overrides)
        return cls(**kwargs)

    def _haar(self, x: torch.Tensor):
        if x.shape[-1] % 2 == 1:
            x = F.pad(x, (0, 1), mode="replicate")
        details = []
        cur = x
        scale = math.sqrt(2.0)
        for _ in range(self.wave_levels):
            if cur.shape[-1] % 2 == 1:
                cur = F.pad(cur, (0, 1), mode="replicate")
            even = cur[..., 0::2]
            odd = cur[..., 1::2]
            approx = (even + odd) / scale
            detail = (even - odd) / scale
            details.append(detail)
            cur = approx
        return details, cur

    def _encode_temporal(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H = x.shape
        flat = x.reshape(B * C, H)
        spec = torch.fft.rfft(flat, dim=-1)
        low = spec[:, : self.k_in]
        feat = torch.cat([low.real, low.imag], dim=-1)
        h = self.temp_drop(self.temp_act(self.temp_in(feat)))

        details, approx = self._haar(flat)
        parts = [layer(detail) for layer, detail in zip(self.wave_detail, details)]
        parts.append(self.wave_approx(approx))
        wave = self.wave_drop(self.wave_act(self.wave_fuse(torch.cat(parts, dim=-1))))
        residual = self.wave_out(wave)
        h = h + residual if self.use_haar else h + 0.0 * residual
        return h.reshape(B, C, self.d_model)

    def _mix_star(self, h: torch.Tensor) -> torch.Tensor:
        B, C, _ = h.shape
        core = self.mix_gen2(F.gelu(self.mix_gen1(h)))
        if self.training:
            ratio = F.softmax(core, dim=1)
            ratio = ratio.permute(0, 2, 1).reshape(-1, C)
            idx = torch.multinomial(ratio, 1)
            idx = idx.view(B, -1, 1).permute(0, 2, 1)
            core = torch.gather(core, 1, idx)
        else:
            w = F.softmax(core, dim=1)
            core = torch.sum(core * w, dim=1, keepdim=True)
        core = core.expand(-1, C, -1)
        out = self.mix_gen4(F.gelu(self.mix_gen3(torch.cat([h, core], dim=-1))))
        return h + self.mix_drop(out)

    def _mix(self, h: torch.Tensor) -> torch.Tensor:
        if self.mixer_type == "star":
            return self._mix_star(h)
        if self.mixer_type == "self_only":
            feat = torch.cat([h, h, torch.zeros_like(h)], dim=-1)
            delta = self.mix_delta(feat)
            gate = torch.sigmoid(self.mix_gate(feat))
            return h + self.mix_drop(gate * delta)
        mean = h.mean(dim=1, keepdim=True)
        var = ((h - mean) ** 2).mean(dim=1, keepdim=True)
        std = torch.sqrt(var + 1e-5)
        C = h.shape[1]
        feat = torch.cat([h, mean.expand(-1, C, -1), std.expand(-1, C, -1)], dim=-1)
        delta = self.mix_delta(feat)
        gate = torch.sigmoid(self.mix_gate(feat))
        return h + self.mix_drop(gate * delta)

    def _decode(self, h: torch.Tensor) -> torch.Tensor:
        B, C, _ = h.shape
        coef = self.head(h).reshape(B * C, 2 * self.k_out)
        real, imag = coef.split(self.k_out, dim=-1)
        low = torch.complex(real, imag)
        full = torch.zeros(B * C, self.n_out, dtype=low.dtype, device=low.device)
        full[:, : self.k_out] = low
        y = torch.fft.irfft(full, n=self.pred_len, dim=-1)
        return y.reshape(B, C, self.pred_len)

    def forward_norm(self, x_enc: torch.Tensor, bypass_mixer: bool = False):
        B, T, C = x_enc.shape
        assert T == self.seq_len, f"expected lookback {self.seq_len}, got {T}"
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x = x_enc - means
            stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x = x / stdev
        else:
            means = stdev = None
            x = x_enc

        h = self._encode_temporal(x.permute(0, 2, 1))
        if self.mixer_type == "nomixer_ci":
            bypass_mixer = True
        if not bypass_mixer:
            h = self._mix(h)
        y = self._decode(h).permute(0, 2, 1)
        return y, means, stdev

    def forward(self, x_enc: torch.Tensor, bypass_mixer: bool = False) -> torch.Tensor:
        y, means, stdev = self.forward_norm(x_enc, bypass_mixer=bypass_mixer)
        if self.use_norm:
            y = y * stdev + means
        return y


def build_setcast(seq_len: int, pred_len: int, **kwargs) -> SetCast:
    return SetCast(seq_len=seq_len, pred_len=pred_len, **kwargs)


def config_namespace(**kwargs) -> SimpleNamespace:
    return SimpleNamespace(**kwargs)
