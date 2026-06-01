from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import copy
import math
import random
import os
import numpy as np

# Configure ROCm memory allocator to avoid UMA fragmentation
os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True,garbage_collection_threshold:0.8"
# Force ROCm to run on RDNA2 / gfx1030 (e.g. Radeon 680M)
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
import torch
import torch.nn.functional as F
import torch.nn as nn
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset, random_split
from tqdm.auto import tqdm

try:
    from .processing_new import EEGRecording
except Exception:  # pragma: no cover
    try:
        from lib.processing_new import EEGRecording  # type: ignore
    except Exception:  # pragma: no cover
        from processing_new import EEGRecording  # type: ignore

try:
    from lib.processing import build_next_step_sequences, build_reconstruction_sequences  # type: ignore
except Exception:  # pragma: no cover
    @dataclass
    class _SequenceBundle:
        X_seq: np.ndarray
        X_tgt: np.ndarray

    def build_next_step_sequences(recordings: Sequence[EEGRecording], seq_len: int) -> _SequenceBundle:
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        for rec in recordings:
            X = np.asarray(rec.X, dtype=np.float32)
            for t in range(seq_len, len(X)):
                xs.append(X[t - seq_len:t])
                ys.append(X[t])
        if not xs:
            raise ValueError("No next-step sequences available.")
        return _SequenceBundle(np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32))

    def build_reconstruction_sequences(recordings: Sequence[EEGRecording], seq_len: int) -> _SequenceBundle:
        xs: List[np.ndarray] = []
        for rec in recordings:
            X = np.asarray(rec.X, dtype=np.float32)
            for t in range(seq_len - 1, len(X)):
                xs.append(X[t - seq_len + 1:t + 1])
        if not xs:
            raise ValueError("No reconstruction sequences available.")
        arr = np.stack(xs).astype(np.float32)
        return _SequenceBundle(arr, arr.copy())

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    DEVICE
except NameError:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Disable cuDNN / MIOpen to avoid ROCm nn.LSTM NaN bugs on RDNA2/3
torch.backends.cudnn.enabled = False

def _proportional_sample_counts(counts: Sequence[int], max_total: Optional[int], *, seed: int = 42) -> List[int]:
    """Allocate at most max_total samples across recordings without loading all rows."""
    counts_arr = np.asarray([max(0, int(c)) for c in counts], dtype=np.int64)
    total = int(counts_arr.sum())
    if max_total is None or int(max_total) <= 0 or total <= int(max_total):
        return counts_arr.astype(int).tolist()

    max_total = int(max_total)
    raw = counts_arr.astype(np.float64) * (max_total / float(total))
    alloc = np.floor(raw).astype(np.int64)

    # Keep at least one sample from non-empty recordings when possible.
    nonzero = np.flatnonzero(counts_arr > 0)
    if max_total >= len(nonzero):
        alloc[nonzero] = np.maximum(alloc[nonzero], 1)

    # Respect per-recording capacity.
    alloc = np.minimum(alloc, counts_arr)

    # Add remaining samples to the largest fractional remainders.
    remainder = raw - np.floor(raw)
    order_add = np.argsort(-remainder)
    while int(alloc.sum()) < max_total:
        changed = False
        for i in order_add:
            if int(alloc.sum()) >= max_total:
                break
            if alloc[i] < counts_arr[i]:
                alloc[i] += 1
                changed = True
        if not changed:
            break

    # Remove excess, preferring recordings with the smallest fractional remainders.
    order_sub = np.argsort(remainder)
    while int(alloc.sum()) > max_total:
        changed = False
        for i in order_sub:
            if int(alloc.sum()) <= max_total:
                break
            if alloc[i] > 0:
                alloc[i] -= 1
                changed = True
        if not changed:
            break

    return alloc.astype(int).tolist()


def _stack_recording_windows(
    recordings: Sequence[EEGRecording],
    *,
    max_windows: Optional[int] = None,
    seed: int = 42,
    dtype=np.float32,
) -> np.ndarray:
    """Stack a bounded number of windows from memmap-backed recordings.

    Previous versions used np.vstack over all training recordings before applying
    max_train_windows.  That defeats the SSD cache and can exhaust RAM.  This
    function samples per recording first, then materializes only the bounded
    training matrix needed by feature-level models.
    """
    recs = [r for r in recordings if len(r.X) > 0]
    if not recs:
        raise ValueError("No training windows available.")

    counts = [len(r.X) for r in recs]
    alloc = _proportional_sample_counts(counts, max_windows, seed=seed)
    rng = np.random.default_rng(seed)
    parts: List[np.ndarray] = []
    for rec, n_take, n_total in zip(recs, alloc, counts):
        if n_take <= 0:
            continue
        if n_take >= n_total:
            arr = np.asarray(rec.X, dtype=dtype)
        else:
            idx = np.sort(rng.choice(n_total, size=n_take, replace=False))
            arr = np.asarray(rec.X[idx], dtype=dtype)
        if len(arr):
            parts.append(arr)

    if not parts:
        raise ValueError("No training windows remained after sampling.")
    return np.concatenate(parts, axis=0).astype(dtype, copy=False)


class RAMWindowsDataset(torch.utils.data.Dataset):
    def __init__(self, windows_list: List[np.ndarray], indices_list: List[np.ndarray], max_windows: Optional[int] = None, seed: int = 42):
        counts = [len(idxs) for idxs in indices_list]
        alloc = _proportional_sample_counts(counts, max_windows, seed=seed)
        rng = np.random.default_rng(seed)

        all_windows = []
        for w, idxs, n_take in zip(windows_list, indices_list, alloc):
            if len(idxs) == 0 or n_take <= 0:
                continue
            idxs = np.asarray(idxs)
            if n_take < len(idxs):
                local = np.sort(rng.choice(len(idxs), size=n_take, replace=False))
                idxs = idxs[local]
            all_windows.append(np.asarray(w[idxs], dtype=np.float32))

        if not all_windows:
            self.data = torch.empty((0,), dtype=torch.float32)
            self.total = 0
            return

        data = np.concatenate(all_windows, axis=0).astype(np.float32, copy=False)
        self.total = len(data)
        self.data = torch.from_numpy(data)

    def __len__(self):
        return self.total

    def __getitem__(self, idx):
        return (self.data[idx], )


class _ArticleConvVAE(nn.Module):
    def __init__(
        self,
        window_len: int,
        n_channels: int,
        latent_dim: int,
        conv_channels: Sequence[int] = (32, 64, 128),
        hidden_dim: int = 128,
        sigma2_init: float = 1.0,
        sigma2_offset: float = 1e-4,
    ):
        super().__init__()
        self.window_len = int(window_len)
        self.n_channels = int(n_channels)
        self.latent_dim = int(latent_dim)
        self.sigma2_offset = float(sigma2_offset)

        enc_layers: List[nn.Module] = []
        in_ch = self.n_channels
        for out_ch in conv_channels:
            enc_layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=2, padding=1))
            enc_layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_ch = out_ch
        self.encoder_conv = nn.Sequential(*enc_layers)

        with torch.no_grad():
            dummy = torch.zeros(1, self.n_channels, self.window_len)
            enc_dummy = self.encoder_conv(dummy)
        self._enc_shape = tuple(enc_dummy.shape[1:])
        flat_dim = int(np.prod(self._enc_shape))

        self.encoder_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, flat_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        dec_layers: List[nn.Module] = []
        dec_channels = list(reversed(conv_channels))
        in_ch = dec_channels[0]
        for out_ch in dec_channels[1:]:
            dec_layers.append(nn.ConvTranspose1d(in_ch, out_ch, kernel_size=4, stride=2, padding=1))
            dec_layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_ch = out_ch
        dec_layers.append(nn.ConvTranspose1d(in_ch, self.n_channels, kernel_size=4, stride=2, padding=1))
        self.decoder_conv = nn.Sequential(*dec_layers)

        sigma2_init = max(float(sigma2_init), 1e-6)
        init_raw = math.log(math.exp(sigma2_init - self.sigma2_offset) - 1.0) if sigma2_init > self.sigma2_offset else 0.0
        self.log_sigma2_raw = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))

    @property
    def sigma2(self) -> torch.Tensor:
        return F.softplus(self.log_sigma2_raw) + self.sigma2_offset

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, C]
        h = x.transpose(1, 2)  # [B, C, T]
        h = self.encoder_conv(h)
        h = self.encoder_head(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(min=-20.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.decoder_head(z)
        h = h.view(z.shape[0], *self._enc_shape)
        xhat = self.decoder_conv(h)
        if xhat.shape[-1] != self.window_len:
            xhat = F.interpolate(xhat, size=self.window_len, mode="linear", align_corners=False)
        return xhat.transpose(1, 2)  # [B, T, C]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        xhat = self.decode(z)
        return xhat, mu, logvar

    def reconstruction_nll(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        xhat = self.decode(z)
        d = x.shape[1] * x.shape[2]
        sse = (x - xhat).pow(2).sum(dim=(1, 2))
        sigma2 = self.sigma2
        return 0.5 * (sse / sigma2 + d * torch.log(sigma2) + d * math.log(2.0 * math.pi))

    def elbo_components(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        xhat, mu, logvar = self.forward(x)
        d = x.shape[1] * x.shape[2]

        sse = (x - xhat).pow(2).sum(dim=(1, 2))
        sigma2 = self.sigma2
        recon_nll = 0.5 * (sse / sigma2 + d * torch.log(sigma2) + d * math.log(2.0 * math.pi))

        kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(dim=1)
        loss = (recon_nll + kl).mean()

        return {
            "loss": loss,
            "recon": recon_nll.mean(),
            "kl": kl.mean(),
            "sigma2": sigma2.detach(),
        }


class _ArticleSeqPredictor(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, k-1, latent_dim]
        h, _ = self.lstm(x)
        return self.head(h)  # [B, k-1, latent_dim]


class VAELSTMArticleDetector:
    """
    Paper-faithful data flow:
        raw local windows -> VAE ELBO
        embedding sequences -> LSTM sequence prediction
        training loss on final predicted embedding only

    Assumes each recording exposes raw windows of shape:
        [n_windows, l_win, n_channels]   or   [n_windows, n_channels, l_win]
    """

    def __init__(
        self,
        *,
        seq_len: int = 5,
        latent_dim: int = 32,
        conv_channels: Sequence[int] = (32, 64, 128),
        vae_hidden: int = 128,
        pred_hidden: int = 64,
        pred_layers: int = 2,
        pred_dropout: float = 0.0,
        score_aggregation: Literal["final", "sum", "mean", "max"] = "sum",
        lr_vae: float = 1e-3,
        lr_pred: float = 1e-3,
        sigma2_init: float = 1.0,
        sigma2_offset: float = 1e-4,
        window_attr: Optional[str] = None,
        channels_last: Optional[bool] = None,
        seed: int = 42,
    ):
        self.seq_len = int(seq_len)
        self.latent_dim = int(latent_dim)
        self.conv_channels = tuple(conv_channels)
        self.vae_hidden = int(vae_hidden)
        self.pred_hidden = int(pred_hidden)
        self.pred_layers = int(pred_layers)
        self.pred_dropout = float(pred_dropout)
        self.score_aggregation = score_aggregation
        self.lr_vae = float(lr_vae)
        self.lr_pred = float(lr_pred)
        self.sigma2_init = float(sigma2_init)
        self.sigma2_offset = float(sigma2_offset)
        self.window_attr = window_attr
        self.channels_last = channels_last
        self.seed = int(seed)

        self.window_len: Optional[int] = None
        self.n_channels: Optional[int] = None

        self.vae: Optional[_ArticleConvVAE] = None
        self.predictor: Optional[_ArticleSeqPredictor] = None

    def _set_seed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _cfg_get(self, cfg, name: str, default):
        return getattr(cfg, name, default)

    def _pick_window_attr(self, rec) -> np.ndarray:
        candidates: List[str] = []
        if self.window_attr is not None:
            candidates.append(self.window_attr)
        candidates += ["X_raw", "raw_windows", "windows", "W", "X_windows", "signal_windows", "X"]

        arr = None
        used_attr = None
        for attr in candidates:
            if hasattr(rec, attr):
                arr = np.asarray(getattr(rec, attr), dtype=np.float32)
                used_attr = attr
                break

        if arr is None:
            raise AttributeError(
                f"Recording {getattr(rec, 'name', '<unnamed>')} has no raw-window attribute. "
                f"Tried: {candidates}. This detector requires raw windows, not rec.X features."
            )

        if arr.ndim != 3:
            raise ValueError(
                f"{used_attr} must be 3D [n_windows, l_win, n_channels] or [n_windows, n_channels, l_win], "
                f"got shape {arr.shape}."
            )

        if self.channels_last is False:
            arr = np.transpose(arr, (0, 2, 1))
        elif self.channels_last is None:
            # heuristic: EEG channels are usually small (e.g. 8), window length is larger
            if arr.shape[1] <= 32 and arr.shape[2] > arr.shape[1]:
                arr = np.transpose(arr, (0, 2, 1))

        return arr.astype(np.float32, copy=False)

    def _get_windows_by_recording(self, recordings: Sequence) -> List[np.ndarray]:
        windows_by_rec = [self._pick_window_attr(rec) for rec in recordings]
        shapes = {(w.shape[1], w.shape[2]) for w in windows_by_rec}
        if len(shapes) != 1:
            raise ValueError(f"All recordings must have the same [l_win, n_channels]. Got: {sorted(shapes)}")
        self.window_len, self.n_channels = next(iter(shapes))
        return windows_by_rec

    def _build_models_if_needed(self) -> None:
        if self.window_len is None or self.n_channels is None:
            raise RuntimeError("Call fit() first or provide recordings to infer input shape.")
        if self.vae is None:
            self.vae = _ArticleConvVAE(
                window_len=self.window_len,
                n_channels=self.n_channels,
                latent_dim=self.latent_dim,
                conv_channels=self.conv_channels,
                hidden_dim=self.vae_hidden,
                sigma2_init=self.sigma2_init,
                sigma2_offset=self.sigma2_offset,
            ).to(DEVICE)
        if self.predictor is None:
            self.predictor = _ArticleSeqPredictor(
                latent_dim=self.latent_dim,
                hidden_dim=self.pred_hidden,
                num_layers=self.pred_layers,
                dropout=self.pred_dropout,
            ).to(DEVICE)

    def _candidate_sequence_ends(self, windows_by_rec: Sequence[np.ndarray]) -> List[Tuple[int, int]]:
        seq_ends: List[Tuple[int, int]] = []
        for ridx, w in enumerate(windows_by_rec):
            n = len(w)
            for end in range(self.seq_len - 1, n):
                seq_ends.append((ridx, end))
        return seq_ends

    def _make_article_split(
        self,
        windows_by_rec: Sequence[np.ndarray],
        val_fraction: float,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[Tuple[int, int]], List[Tuple[int, int]]]:
        """
        Select validation sequences first.
        Exclude every window touched by a validation sequence from VAE training.
        Exclude every sequence touching any validation window from predictor training.
        Returns train_indices, val_indices instead of arrays.
        """
        seq_ends = self._candidate_sequence_ends(windows_by_rec)
        if not seq_ends:
            raise ValueError("No valid sequences. Increase recording length or reduce seq_len.")

        rng = np.random.default_rng(self.seed)
        n_val_seq = int(round(val_fraction * len(seq_ends)))
        if len(seq_ends) > 1:
            n_val_seq = max(1, min(n_val_seq, len(seq_ends) - 1))
        else:
            n_val_seq = 0

        perm = rng.permutation(len(seq_ends))
        val_ids = set(perm[:n_val_seq].tolist())

        val_window_masks = [np.zeros(len(w), dtype=bool) for w in windows_by_rec]
        for sid in val_ids:
            ridx, end = seq_ends[sid]
            start = end - self.seq_len + 1
            val_window_masks[ridx][start:end + 1] = True

        train_seq_ends: List[Tuple[int, int]] = []
        val_seq_ends: List[Tuple[int, int]] = []

        for sid, (ridx, end) in enumerate(seq_ends):
            start = end - self.seq_len + 1
            touches_val = bool(val_window_masks[ridx][start:end + 1].any())
            if sid in val_ids:
                val_seq_ends.append((ridx, end))
            elif not touches_val:
                train_seq_ends.append((ridx, end))

        if not train_seq_ends:
            raise ValueError("No predictor training sequences left after validation exclusion. Reduce val_fraction or seq_len.")

        train_indices_by_rec = [np.nonzero(~mask)[0] for mask in val_window_masks]
        val_indices_by_rec = [np.nonzero(mask)[0] for mask in val_window_masks]

        return train_indices_by_rec, val_indices_by_rec, train_seq_ends, val_seq_ends

    def _concat_nonempty(self, xs: Sequence[np.ndarray], ndim: int) -> np.ndarray:
        xs = [x for x in xs if len(x) > 0]
        if xs:
            return np.concatenate(xs, axis=0).astype(np.float32, copy=False)
        shape = (0,) + (0,) * (ndim - 1)
        return np.empty(shape, dtype=np.float32)

    def _fit_vae(self, train_ds: torch.utils.data.Dataset, val_ds: torch.utils.data.Dataset, *, epochs: int, cfg) -> Dict[str, List[float]]:
        assert self.vae is not None

        batch_size = int(self._cfg_get(cfg, "batch_size", 128))
        patience = int(self._cfg_get(cfg, "patience", 10))
        min_epochs = int(self._cfg_get(cfg, "min_epochs", 10))

        if len(val_ds) == 0:
            subset_len = min(len(train_ds), batch_size)
            val_ds = torch.utils.data.Subset(train_ds, range(subset_len))

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

        opt = torch.optim.Adam(self.vae.parameters(), lr=self.lr_vae)

        best_state = copy.deepcopy(self.vae.state_dict())
        best_val = float("inf")
        bad_epochs = 0

        hist = {
            "train": [],
            "val": [],
            "train_recon": [],
            "val_recon": [],
            "train_kl": [],
            "val_kl": [],
            "sigma2": [],
        }

        for epoch in tqdm(range(epochs), desc="VAE Epochs", leave=False):
            self.vae.train()
            tr_loss = tr_recon = tr_kl = 0.0
            ntr = 0

            for (x,) in train_loader:
                x = x.to(DEVICE)
                opt.zero_grad()
                comp = self.vae.elbo_components(x)
                comp["loss"].backward()
                torch.nn.utils.clip_grad_value_(self.vae.parameters(), 1.0)
                opt.step()

                bs = x.shape[0]
                tr_loss += float(comp["loss"].item()) * bs
                tr_recon += float(comp["recon"].item()) * bs
                tr_kl += float(comp["kl"].item()) * bs
                ntr += bs

            tr_loss /= max(ntr, 1)
            tr_recon /= max(ntr, 1)
            tr_kl /= max(ntr, 1)

            self.vae.eval()
            va_loss = va_recon = va_kl = 0.0
            nva = 0
            with torch.no_grad():
                for (x,) in val_loader:
                    x = x.to(DEVICE)
                    comp = self.vae.elbo_components(x)
                    bs = x.shape[0]
                    va_loss += float(comp["loss"].item()) * bs
                    va_recon += float(comp["recon"].item()) * bs
                    va_kl += float(comp["kl"].item()) * bs
                    nva += bs

            va_loss /= max(nva, 1)
            va_recon /= max(nva, 1)
            va_kl /= max(nva, 1)

            hist["train"].append(tr_loss)
            hist["val"].append(va_loss)
            hist["train_recon"].append(tr_recon)
            hist["val_recon"].append(va_recon)
            hist["train_kl"].append(tr_kl)
            hist["val_kl"].append(va_kl)
            hist["sigma2"].append(float(self.vae.sigma2.detach().cpu().item()))

            if va_loss < best_val - 1e-8:
                best_val = va_loss
                best_state = copy.deepcopy(self.vae.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1

            if epoch + 1 >= min_epochs and bad_epochs >= patience:
                break
                
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self.vae.load_state_dict(best_state)
        return hist

    def encode_windows(self, windows: np.ndarray, batch_size: int = 512) -> np.ndarray:
        assert self.vae is not None
        self.vae.eval()

        zs: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(windows), batch_size):
                xb = torch.from_numpy(windows[i:i + batch_size].astype(np.float32)).to(DEVICE)
                mu, _ = self.vae.encode(xb)
                zs.append(mu.cpu().numpy())
        return np.concatenate(zs, axis=0) if zs else np.empty((0, self.latent_dim), dtype=np.float32)

    def _build_predictor_arrays(
        self,
        embeddings_by_rec: Sequence[np.ndarray],
        seq_ends: Sequence[Tuple[int, int]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []

        for ridx, end in seq_ends:
            z = embeddings_by_rec[ridx]
            start = end - self.seq_len + 1
            x_seq = z[start:end]          # e1 ... e(k-1)
            y_seq = z[start + 1:end + 1]  # e2 ... ek
            xs.append(x_seq.astype(np.float32, copy=False))
            ys.append(y_seq.astype(np.float32, copy=False))

        if not xs:
            return (
                np.empty((0, self.seq_len - 1, self.latent_dim), dtype=np.float32),
                np.empty((0, self.seq_len - 1, self.latent_dim), dtype=np.float32),
            )

        return np.stack(xs, axis=0), np.stack(ys, axis=0)

    def _fit_predictor(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        *,
        epochs: int,
        cfg,
    ) -> Dict[str, List[float]]:
        assert self.predictor is not None

        batch_size = int(self._cfg_get(cfg, "batch_size", 128))
        patience = int(self._cfg_get(cfg, "patience", 10))
        min_epochs = int(self._cfg_get(cfg, "min_epochs", 10))

        if len(x_val) == 0:
            x_val = x_train[: min(len(x_train), batch_size)]
            y_val = y_train[: min(len(y_train), batch_size)]

        train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
        val_ds = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val))

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

        opt = torch.optim.Adam(self.predictor.parameters(), lr=self.lr_pred)

        best_state = copy.deepcopy(self.predictor.state_dict())
        best_val = float("inf")
        bad_epochs = 0

        hist = {"train": [], "val": []}

        for epoch in tqdm(range(epochs), desc="Predictor Epochs", leave=False):
            self.predictor.train()
            tr = 0.0
            ntr = 0

            for xb, yb in train_loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                opt.zero_grad()
                pred = self.predictor(xb)
                loss = F.mse_loss(pred[:, -1, :], yb[:, -1, :], reduction="mean")
                loss.backward()
                torch.nn.utils.clip_grad_value_(self.predictor.parameters(), 1.0)
                opt.step()

                bs = xb.shape[0]
                tr += float(loss.item()) * bs
                ntr += bs

            tr /= max(ntr, 1)

            self.predictor.eval()
            va = 0.0
            nva = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(DEVICE)
                    yb = yb.to(DEVICE)
                    pred = self.predictor(xb)
                    loss = F.mse_loss(pred[:, -1, :], yb[:, -1, :], reduction="mean")

                    bs = xb.shape[0]
                    va += float(loss.item()) * bs
                    nva += bs

            va /= max(nva, 1)

            hist["train"].append(tr)
            hist["val"].append(va)

            if va < best_val - 1e-8:
                best_val = va
                best_state = copy.deepcopy(self.predictor.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1

            if epoch + 1 >= min_epochs and bad_epochs >= patience:
                break
                
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self.predictor.load_state_dict(best_state)
        return hist

    def fit(
        self,
        train_recordings: Sequence,
        *,
        epochs_vae: int = 60,
        epochs_pred: int = 60,
        cfg=None,
    ) -> Dict[str, Dict[str, List[float]]]:
        self._set_seed()

        windows_by_rec = self._get_windows_by_recording(train_recordings)
        self._build_models_if_needed()

        val_fraction = float(self._cfg_get(cfg, "val_fraction", 0.1))

        train_indices_by_rec, val_indices_by_rec, train_seq_ends, val_seq_ends = self._make_article_split(
            windows_by_rec,
            val_fraction=val_fraction,
        )

        max_train_windows = int(self._cfg_get(cfg, "max_train_windows", 50000))

        train_ds = RAMWindowsDataset(windows_by_rec, train_indices_by_rec, max_windows=max_train_windows, seed=self.seed)
        val_ds = RAMWindowsDataset(windows_by_rec, val_indices_by_rec, seed=self.seed + 1)

        if len(train_ds) == 0:
            raise ValueError("No VAE training windows left after validation exclusion.")

        vae_hist = self._fit_vae(train_ds, val_ds, epochs=epochs_vae, cfg=cfg)


        embeddings_by_rec = [self.encode_windows(w) for w in windows_by_rec]
        x_train, y_train = self._build_predictor_arrays(embeddings_by_rec, train_seq_ends)
        x_val, y_val = self._build_predictor_arrays(embeddings_by_rec, val_seq_ends)

        if len(x_train) > max_train_windows:
            idx = np.random.choice(len(x_train), max_train_windows, replace=False)
            x_train = x_train[idx]
            y_train = y_train[idx]

        if len(x_train) == 0:
            raise ValueError("No predictor training sequences left.")

        pred_hist = self._fit_predictor(x_train, y_train, x_val, y_val, epochs=epochs_pred, cfg=cfg)

        # Precompute prediction error covariance for Mahalanobis scoring
        self.predictor.eval()
        errors = []
        with torch.no_grad():
            for i in range(0, len(x_train), 512):
                xb = torch.from_numpy(x_train[i:i+512]).to(DEVICE)
                yb = torch.from_numpy(y_train[i:i+512]).to(DEVICE)
                pred = self.predictor(xb)
                err = pred[:, -1, :] - yb[:, -1, :]
                errors.append(err.cpu().numpy())
        if errors:
            import numpy as np
            err_concat = np.concatenate(errors, axis=0)
            cov = np.cov(err_concat, rowvar=False)
            cov += np.eye(cov.shape[0]) * 1e-6
            self._pred_err_inv_cov = torch.from_numpy(np.linalg.inv(cov)).float().to(DEVICE)
        else:
            self._pred_err_inv_cov = None

        return {
            "vae": vae_hist,
            "predictor": pred_hist,
        }

    @staticmethod
    def _aggregate_sequence_scores(vals: torch.Tensor, mode: str) -> torch.Tensor:
        """Aggregate per-step sequence scores with paper-faithful ``sum`` default."""
        if vals.ndim != 2:
            raise ValueError("vals must have shape [batch, sequence_steps].")
        if mode == "final":
            return vals[:, -1]
        if mode == "sum":
            return vals.sum(dim=1)
        if mode == "mean":
            return vals.mean(dim=1)
        if mode == "max":
            return vals.max(dim=1).values
        raise ValueError("score_aggregation must be 'final', 'sum', 'mean', or 'max'.")

    def _score_one_recording(
        self,
        windows: np.ndarray,
        *,
        score_type: Literal["pred_recon_nll", "latent_pred_mse", "vae_recon_nll", "latent_pred_mahalanobis", "latent_pred_cosine"] = "pred_recon_nll",
        score_aggregation: Optional[Literal["final", "sum", "mean", "max"]] = None,
        batch_size: int = 512,
    ) -> np.ndarray:
        """Score one recording using a causal VAE-LSTM sequence ending at each window.

        The previous implementation scored only the final predicted window.  The
        VAE-LSTM article defines the anomaly score as the sum of prediction /
        reconstruction errors across the k-1 predicted windows in the sequence.
        ``score_aggregation='sum'`` implements that paper-style behaviour while
        preserving ``'final'`` for backward compatibility.
        """
        assert self.vae is not None
        assert self.predictor is not None

        n = len(windows)
        scores = np.full(n, np.nan, dtype=np.float64)
        if n < self.seq_len:
            return scores

        aggregation = score_aggregation or self.score_aggregation
        z = self.encode_windows(windows, batch_size=batch_size)

        x_seqs: List[np.ndarray] = []
        z_target_seqs: List[np.ndarray] = []
        x_target_seqs: List[np.ndarray] = []
        ends: List[int] = []

        for end in range(self.seq_len - 1, n):
            start = end - self.seq_len + 1
            # Inputs are embeddings e_1 .. e_{k-1}; targets are e_2 .. e_k.
            x_seqs.append(z[start:end])
            z_target_seqs.append(z[start + 1:end + 1])
            x_target_seqs.append(windows[start + 1:end + 1])
            ends.append(end)

        x_seqs_np = np.stack(x_seqs, axis=0).astype(np.float32)
        z_targets_np = np.stack(z_target_seqs, axis=0).astype(np.float32)
        x_targets_np = np.stack(x_target_seqs, axis=0).astype(np.float32)

        self.vae.eval()
        self.predictor.eval()

        out_scores: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(x_seqs_np), batch_size):
                xb = torch.from_numpy(x_seqs_np[i:i + batch_size]).to(DEVICE)
                ztrue = torch.from_numpy(z_targets_np[i:i + batch_size]).to(DEVICE)
                xtrue = torch.from_numpy(x_targets_np[i:i + batch_size]).to(DEVICE)

                pred_seq = self.predictor(xb)  # [B, k-1, latent]
                bsz, steps, latent = pred_seq.shape

                if score_type == "latent_pred_mse":
                    step_scores = (pred_seq - ztrue).pow(2).mean(dim=2)
                elif score_type == "latent_pred_mahalanobis":
                    err = pred_seq - ztrue
                    if hasattr(self, '_pred_err_inv_cov') and self._pred_err_inv_cov is not None:
                        inv_cov = self._pred_err_inv_cov
                        step_scores = torch.einsum('bsi,ij,bsj->bs', err, inv_cov, err)
                    else:
                        step_scores = (pred_seq - ztrue).pow(2).mean(dim=2)
                elif score_type == "latent_pred_cosine":
                    cos_sim = torch.nn.functional.cosine_similarity(pred_seq, ztrue, dim=2)
                    step_scores = 1.0 - cos_sim
                else:
                    xtrue_flat = xtrue.reshape(bsz * steps, xtrue.shape[-2], xtrue.shape[-1])
                    if score_type == "vae_recon_nll":
                        mu_true, _ = self.vae.encode(xtrue_flat)
                        nll = self.vae.reconstruction_nll(xtrue_flat, mu_true)
                    elif score_type == "pred_recon_nll":
                        zpred_flat = pred_seq.reshape(bsz * steps, latent)
                        nll = self.vae.reconstruction_nll(xtrue_flat, zpred_flat)
                    else:
                        raise ValueError(f"Unknown score_type={score_type!r}")
                    step_scores = nll.reshape(bsz, steps)

                s = self._aggregate_sequence_scores(step_scores, aggregation)
                out_scores.append(s.cpu().numpy())

        out_scores_np = np.concatenate(out_scores, axis=0)
        scores[np.asarray(ends)] = out_scores_np.astype(np.float64)
        return scores

    def score_recordings(
        self,
        recordings: Sequence,
        *,
        score_type: Literal["pred_recon_nll", "latent_pred_mse", "vae_recon_nll", "latent_pred_mahalanobis", "latent_pred_cosine"] = "pred_recon_nll",
        score_aggregation: Optional[Literal["final", "sum", "mean", "max"]] = None,
        batch_size: int = 512,
    ) -> Dict[str, np.ndarray]:
        if self.vae is None or self.predictor is None:
            raise RuntimeError("Call fit() before score_recordings().")

        out: Dict[str, np.ndarray] = {}
        for rec in recordings:
            windows = self._pick_window_attr(rec)
            name = getattr(rec, "name", f"recording_{len(out)}")
            out[name] = self._score_one_recording(
                windows,
                score_type=score_type,
                score_aggregation=score_aggregation,
                batch_size=batch_size,
            )
        return out

class VAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 32, hidden_dims: Sequence[int] = (128, 64)):
        super().__init__()
        enc = []
        prev = input_dim
        for h in hidden_dims:
            enc += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.encoder = nn.Sequential(*enc)
        self.fc_mu = nn.Linear(prev, latent_dim)
        self.fc_logvar = nn.Linear(prev, latent_dim)

        dec = []
        prev = latent_dim
        for h in hidden_dims[::-1]:
            dec += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec += [nn.Linear(prev, input_dim)]
        self.decoder = nn.Sequential(*dec)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        xhat = self.decode(z)
        return xhat, mu, logvar


class LatentPredictor(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int = 64, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class Seq2SeqLSTMAE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, latent_dim: int = 32, num_layers: int = 1):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.out = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.encoder(x)
        context = self.to_latent(h_n[-1])
        dec_h0 = self.from_latent(context).unsqueeze(0)
        dec_c0 = torch.zeros_like(dec_h0)
        dec_in = torch.zeros_like(x)
        dec_out, _ = self.decoder(dec_in, (dec_h0, dec_c0))
        return self.out(dec_out)


@dataclass
class TrainConfig:
    batch_size: int = 128
    val_fraction: float = 0.1
    patience: int = 10
    min_epochs: int = 10
    max_train_windows: int = 50000


class EarlyStopper:
    def __init__(self, patience: int, min_epochs: int = 10):
        self.patience = patience
        self.min_epochs = min_epochs
        self.best_loss = np.inf
        self.best_state = None
        self.wait = 0

    def step(self, model: nn.Module, loss: float, epoch: int) -> bool:
        if loss < self.best_loss - 1e-7:   # require meaningful improvement
            self.best_loss = loss
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            self.wait = 0
            return False
        self.wait += 1
        return epoch >= self.min_epochs and self.wait >= self.patience

    def restore(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


class VAELSTMDetector:
    def __init__(
        self,
        input_dim: int,
        seq_len: int = 5,
        latent_dim: int = 32,
        vae_hidden: Sequence[int] = (128, 64),
        pred_hidden: int = 64,
        pred_layers: int = 1,
        beta: float = 1e-3,
        lr_vae: float = 1e-3,
        lr_pred: float = 1e-3,
        seed: int = 42,
    ):
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.beta = beta
        self.lr_vae = lr_vae
        self.lr_pred = lr_pred
        self.seed = seed
        self.vae = VAE(input_dim, latent_dim, vae_hidden).to(DEVICE)
        self.predictor = LatentPredictor(latent_dim, pred_hidden, pred_layers).to(DEVICE)

    def _set_seed(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _fit_module(
        self,
        model: nn.Module,
        loader_train: DataLoader,
        loader_val: DataLoader,
        *,
        loss_fn,
        optimizer: torch.optim.Optimizer,
        epochs: int,
        cfg: TrainConfig,
    ) -> Dict[str, List[float]]:
        hist = {"train": [], "val": []}
        stopper = EarlyStopper(cfg.patience, cfg.min_epochs)
        for epoch in tqdm(range(epochs), desc=f"{model.__class__.__name__} Epochs", leave=False, dynamic_ncols=True):
            model.train()
            train_loss = 0.0
            n_train = 0
            for batch in loader_train:
                batch = [b.to(DEVICE) for b in batch]
                optimizer.zero_grad()
                loss = loss_fn(*batch)
                loss.backward()
                optimizer.step()
                bs = batch[0].shape[0]
                train_loss += float(loss.item()) * bs
                n_train += bs
            train_loss /= max(1, n_train)

            model.eval()
            val_loss = 0.0
            n_val = 0
            with torch.no_grad():
                for batch in loader_val:
                    batch = [b.to(DEVICE) for b in batch]
                    loss = loss_fn(*batch)
                    bs = batch[0].shape[0]
                    val_loss += float(loss.item()) * bs
                    n_val += bs
            val_loss /= max(1, n_val)

            hist["train"].append(train_loss)
            hist["val"].append(val_loss)
            if stopper.step(model, val_loss, epoch):
                break
        stopper.restore(model)
        return hist

    def fit(
        self,
        train_recordings: Sequence[EEGRecording],
        *,
        epochs_vae: int = 60,
        epochs_pred: int = 60,
        cfg: TrainConfig = TrainConfig(),
    ) -> Dict[str, Dict[str, List[float]]]:
        self._set_seed()
        X_train = np.vstack([r.X for r in train_recordings]).astype(np.float32)
        ds_vae = TensorDataset(torch.from_numpy(X_train))
        n_val = max(1, int(round(cfg.val_fraction * len(ds_vae))))
        n_train = len(ds_vae) - n_val
        train_vae, val_vae = random_split(ds_vae, [n_train, n_val], generator=torch.Generator().manual_seed(self.seed))

        vae_hist = self._fit_module(
            self.vae,
            DataLoader(train_vae, batch_size=cfg.batch_size, shuffle=True),
            DataLoader(val_vae, batch_size=cfg.batch_size, shuffle=False),
            loss_fn=self._vae_loss,
            optimizer=torch.optim.Adam(self.vae.parameters(), lr=self.lr_vae),
            epochs=epochs_vae,
            cfg=cfg,
        )

        seqs = build_next_step_sequences(train_recordings, self.seq_len)
        latents = self.encode_array(np.vstack([r.X for r in train_recordings]).astype(np.float32))
        starts = np.cumsum([0] + [len(r.X) for r in train_recordings[:-1]])
        latent_seqs, latent_tgts = [], []
        ptr = 0
        for rec in train_recordings:
            mu_rec = latents[ptr:ptr + len(rec.X)]
            ptr += len(rec.X)
            for t in range(self.seq_len, len(mu_rec)):
                latent_seqs.append(mu_rec[t - self.seq_len:t])
                latent_tgts.append(mu_rec[t])
        latent_seqs = np.asarray(latent_seqs, dtype=np.float32)
        latent_tgts = np.asarray(latent_tgts, dtype=np.float32)
        ds_pred = TensorDataset(torch.from_numpy(latent_seqs), torch.from_numpy(latent_tgts))
        n_val = max(1, int(round(cfg.val_fraction * len(ds_pred))))
        n_train = len(ds_pred) - n_val
        train_pred, val_pred = random_split(ds_pred, [n_train, n_val], generator=torch.Generator().manual_seed(self.seed))

        pred_hist = self._fit_module(
            self.predictor,
            DataLoader(train_pred, batch_size=cfg.batch_size, shuffle=True),
            DataLoader(val_pred, batch_size=cfg.batch_size, shuffle=False),
            loss_fn=self._pred_loss,
            optimizer=torch.optim.Adam(self.predictor.parameters(), lr=self.lr_pred),
            epochs=epochs_pred,
            cfg=cfg,
        )
        return {"vae": vae_hist, "predictor": pred_hist}

    def _vae_loss(self, x: torch.Tensor) -> torch.Tensor:
        xhat, mu, logvar = self.vae(x)
        recon = nn.functional.mse_loss(xhat, x, reduction="mean")
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon + self.beta * kld

    def _pred_loss(self, x_seq: torch.Tensor, y_tgt: torch.Tensor) -> torch.Tensor:
        pred = self.predictor(x_seq)
        return nn.functional.mse_loss(pred, y_tgt, reduction="mean")

    def encode_array(self, X: np.ndarray) -> np.ndarray:
        self.vae.eval()
        with torch.no_grad():
            x = torch.from_numpy(X.astype(np.float32)).to(DEVICE)
            mu, _ = self.vae.encode(x)
            return mu.cpu().numpy()

    def score_recordings(
        self,
        recordings: Sequence[EEGRecording],
        *,
        score_type: Literal["feature_pred_mse", "latent_pred_mse"] = "feature_pred_mse",
        batch_size: int = 512,
    ) -> Dict[str, np.ndarray]:
        """Score recordings with a single batched forward pass per recording.

        The previous implementation scored windows one-by-one inside a Python
        loop (O(n) GPU round-trips).  This version pre-stacks all input sequences
        and runs batched inference, matching the pattern used by
        LSTMSequencePredictorDetector and GMLPSequencePredictorDetector.
        """
        self.vae.eval()
        self.predictor.eval()
        out: Dict[str, np.ndarray] = {}
        for rec in recordings:
            X = rec.X.astype(np.float32)
            mu = self.encode_array(X)
            n = len(X)
            scores = np.full(n, np.nan, dtype=np.float64)
            if n <= self.seq_len:
                out[rec.name] = scores
                continue

            n_seqs = n - self.seq_len
            # Stack all [seq_len, latent_dim] input sequences: shape [n_seqs, seq_len, latent_dim]
            seqs = np.stack(
                [mu[t - self.seq_len:t] for t in range(self.seq_len, n)], axis=0
            ).astype(np.float32)

            if score_type == "latent_pred_mse":
                targets_mu = mu[self.seq_len:].astype(np.float32)  # [n_seqs, latent_dim]
            else:
                targets_x = X[self.seq_len:].astype(np.float32)   # [n_seqs, input_dim]

            with torch.no_grad():
                vals: List[np.ndarray] = []
                for i in range(0, n_seqs, batch_size):
                    xb = torch.from_numpy(seqs[i:i + batch_size]).to(DEVICE)
                    mu_pred = self.predictor(xb)  # [B, latent_dim]
                    if score_type == "latent_pred_mse":
                        tgt = torch.from_numpy(targets_mu[i:i + batch_size]).to(DEVICE)
                        err = (mu_pred - tgt).pow(2).mean(dim=1)
                    else:  # feature_pred_mse
                        x_pred = self.vae.decode(mu_pred)  # [B, input_dim]
                        tgt = torch.from_numpy(targets_x[i:i + batch_size]).to(DEVICE)
                        err = (x_pred - tgt).pow(2).mean(dim=1)
                    vals.append(err.cpu().numpy())

            scores[self.seq_len:] = np.concatenate(vals).astype(np.float64)
            out[rec.name] = scores
        return out


class LSTMAEDetector:
    def __init__(
        self,
        input_dim: int,
        seq_len: int = 5,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        lr: float = 1e-3,
        seed: int = 42,
    ):
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.lr = lr
        self.seed = seed
        self.model = Seq2SeqLSTMAE(input_dim, hidden_dim, latent_dim).to(DEVICE)

    def _set_seed(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def fit(self, train_recordings: Sequence[EEGRecording], *, epochs: int = 60, cfg: TrainConfig = TrainConfig()) -> Dict[str, List[float]]:
        self._set_seed()
        seqs = build_reconstruction_sequences(train_recordings, self.seq_len)
        ds = TensorDataset(torch.from_numpy(seqs.X_seq), torch.from_numpy(seqs.X_tgt))
        n_val = max(1, int(round(cfg.val_fraction * len(ds))))
        n_train = len(ds) - n_val
        train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(self.seed))

        def loss_fn(x, y):
            yhat = self.model(x)
            return nn.functional.mse_loss(yhat, y, reduction="mean")

        hist = {"train": [], "val": []}
        stopper = EarlyStopper(cfg.patience, cfg.min_epochs)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        for epoch in range(epochs):
            self.model.train()
            tl = 0.0
            nt = 0
            for x, y in DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True):
                x = x.to(DEVICE)
                y = y.to(DEVICE)
                opt.zero_grad()
                loss = loss_fn(x, y)
                loss.backward()
                opt.step()
                bs = x.shape[0]
                tl += float(loss.item()) * bs
                nt += bs
            tl /= max(1, nt)

            self.model.eval()
            vl = 0.0
            nv = 0
            with torch.no_grad():
                for x, y in DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False):
                    x = x.to(DEVICE)
                    y = y.to(DEVICE)
                    loss = loss_fn(x, y)
                    bs = x.shape[0]
                    vl += float(loss.item()) * bs
                    nv += bs
            vl /= max(1, nv)
            hist["train"].append(tl)
            hist["val"].append(vl)
            if stopper.step(self.model, vl, epoch):
                break
        stopper.restore(self.model)
        return hist

    def score_recordings(self, recordings: Sequence[EEGRecording]) -> Dict[str, np.ndarray]:
        self.model.eval()
        out: Dict[str, np.ndarray] = {}
        for rec in recordings:
            X = rec.X.astype(np.float32)
            scores = np.full(len(X), np.nan, dtype=np.float64)
            if len(X) < self.seq_len:
                out[rec.name] = scores
                continue
            with torch.no_grad():
                for t in range(self.seq_len - 1, len(X)):
                    seq = torch.from_numpy(X[t - self.seq_len + 1:t + 1][None, ...]).to(DEVICE)
                    recon = self.model(seq)
                    err = nn.functional.mse_loss(recon[:, -1, :], seq[:, -1, :], reduction="mean")
                    scores[t] = float(err.item())
            out[rec.name] = scores
        return out


class PCADetector:
    """PCA novelty detector with SPE/Q-residual and Hotelling T² scores.

    score_type options:
        - "spe" / "q" / "reconstruction": reconstruction residual error
        - "t2" / "hotelling": Hotelling T² in retained PCA subspace
        - "spe_t2" / "combined": z-normalized SPE + T²

    The combined score is usually a stronger EEG baseline than reconstruction
    error alone because seizure windows may be abnormal either outside the
    retained PCA subspace (high SPE) or inside the retained subspace at unusual
    coordinates (high T²).
    """

    def __init__(
        self,
        n_components: float | int = 0.99,
        *,
        score_type: Literal["spe", "q", "reconstruction", "t2", "hotelling", "spe_t2", "combined"] = "spe_t2",
        eps: float = 1e-12,
        max_train_windows: Optional[int] = None,
        seed: int = 42,
    ):
        self.model = PCA(n_components=n_components)
        self.score_type = score_type
        self.eps = float(eps)
        self.max_train_windows = max_train_windows
        self.seed = int(seed)
        self._spe_center = 0.0
        self._spe_scale = 1.0
        self._t2_center = 0.0
        self._t2_scale = 1.0

    def fit(self, train_recordings: Sequence[EEGRecording]) -> None:
        X = _stack_recording_windows(
            train_recordings,
            max_windows=self.max_train_windows,
            seed=self.seed,
            dtype=np.float64,
        )
        self.model.fit(X)
        spe, t2 = self._score_arrays(X)
        self._spe_center = float(np.nanmedian(spe))
        self._spe_scale = float(np.nanpercentile(spe, 75) - np.nanpercentile(spe, 25))
        self._t2_center = float(np.nanmedian(t2))
        self._t2_scale = float(np.nanpercentile(t2, 75) - np.nanpercentile(t2, 25))
        if not np.isfinite(self._spe_scale) or self._spe_scale <= self.eps:
            self._spe_scale = float(np.nanstd(spe) + self.eps)
        if not np.isfinite(self._t2_scale) or self._t2_scale <= self.eps:
            self._t2_scale = float(np.nanstd(t2) + self.eps)

    def _score_arrays(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        Z = self.model.transform(X)
        Xhat = self.model.inverse_transform(Z)
        spe = np.mean((X - Xhat) ** 2, axis=1)

        ev = np.asarray(getattr(self.model, "explained_variance_", np.ones(Z.shape[1])), dtype=np.float64)
        ev = np.where(ev > self.eps, ev, self.eps)
        t2 = np.sum((Z ** 2) / ev[None, :], axis=1)
        return spe.astype(np.float64), t2.astype(np.float64)

    def _combine_scores(self, spe: np.ndarray, t2: np.ndarray) -> np.ndarray:
        spe_z = (spe - self._spe_center) / self._spe_scale
        t2_z = (t2 - self._t2_center) / self._t2_scale
        return spe_z + t2_z

    def score_recordings(
        self,
        recordings: Sequence[EEGRecording],
        *,
        score_type: Optional[Literal["spe", "q", "reconstruction", "t2", "hotelling", "spe_t2", "combined"]] = None,
    ) -> Dict[str, np.ndarray]:
        st = score_type or self.score_type
        out: Dict[str, np.ndarray] = {}
        for rec in recordings:
            spe, t2 = self._score_arrays(rec.X)
            if st in {"spe", "q", "reconstruction"}:
                scores = spe
            elif st in {"t2", "hotelling"}:
                scores = t2
            elif st in {"spe_t2", "combined"}:
                scores = self._combine_scores(spe, t2)
            else:
                raise ValueError(f"Unknown PCA score_type={st!r}")
            out[rec.name] = np.asarray(scores, dtype=np.float64)
        return out


class GMLPAutoencoder:
    def __init__(self, input_size: int, hidden_size: int, learning_rate: float = 1e-2, epochs: int = 100, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.lr = learning_rate
        self.epochs = epochs
        self.W1 = rng.standard_normal((input_size, hidden_size)) * 0.5
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = rng.standard_normal((hidden_size, input_size)) * 0.1
        self.b2 = np.zeros((1, input_size))
        self.vW1 = np.zeros_like(self.W1)
        self.vb1 = np.zeros_like(self.b1)
        self.vW2 = np.zeros_like(self.W2)
        self.vb2 = np.zeros_like(self.b2)
        self.beta = 0.9

    @staticmethod
    def gaussian(z: np.ndarray) -> np.ndarray:
        return np.exp(-(z ** 2))

    @staticmethod
    def gaussian_deriv(z: np.ndarray, a: np.ndarray) -> np.ndarray:
        return -2.0 * z * a

    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -100, 100)))

    @staticmethod
    def sigmoid_deriv(a: np.ndarray) -> np.ndarray:
        return a * (1.0 - a)

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.gaussian(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        # Linear output: no activation, allows exact reconstruction of any
        # scaled value (sigmoid was bounded to [0,1] which prevents perfect
        # reconstruction for robust_minmax-scaled inputs outside that range)
        self.a2 = self.z2
        return self.a2

    def fit(self, train_recordings: Sequence[EEGRecording], *, batch_size: int = 512) -> None:
        X = np.vstack([r.X for r in train_recordings]).astype(np.float64)
        N = len(X)
        n_batches = max(1, int(np.ceil(N / batch_size)))
        rng = np.random.default_rng(42)

        for epoch in range(self.epochs):
            # Shuffle once per epoch
            idx = rng.permutation(N)
            X_shuf = X[idx]

            for b in range(n_batches):
                Xb = X_shuf[b * batch_size:(b + 1) * batch_size]
                nb = len(Xb)

                out = self.forward(Xb)
                err = out - Xb
                d_out = err / nb                          # normalize by batch size
                # Clip raw gradients before momentum accumulation to prevent
                # exploding updates (complements the post-epoch NaN guard below).
                clip_val = 1.0
                d_out = np.clip(d_out, -clip_val, clip_val)
                d_hid = (d_out @ self.W2.T) * self.gaussian_deriv(self.z1, self.a1)
                d_hid = np.clip(d_hid, -clip_val, clip_val)

                self.vW2 = self.beta * self.vW2 + self.lr * (self.a1.T @ d_out)
                self.vb2 = self.beta * self.vb2 + self.lr * np.sum(d_out, axis=0, keepdims=True)
                self.W2 -= self.vW2
                self.b2 -= self.vb2

                self.vW1 = self.beta * self.vW1 + self.lr * (Xb.T @ d_hid)
                self.vb1 = self.beta * self.vb1 + self.lr * np.sum(d_hid, axis=0, keepdims=True)
                self.W1 -= self.vW1
                self.b1 -= self.vb1

            # NaN guard — raise so the MC loop's except ValueError can skip cleanly
            if not np.isfinite(self.W1).all() or not np.isfinite(self.W2).all():
                raise ValueError(
                    f"GMLPAutoencoder: weights became NaN/Inf at epoch {epoch}. "
                    "Try a smaller learning_rate or larger batch_size."
                )

    def score_recordings(self, recordings: Sequence[EEGRecording]) -> Dict[str, np.ndarray]:
        out = {}
        for rec in recordings:
            X = rec.X
            Xhat = self.forward(X)
            out[rec.name] = np.mean((X - Xhat) ** 2, axis=1)
        return out



# ---------------------------------------------------------------------------
# Temporal feature predictors for sensitivity-first experiments
# ---------------------------------------------------------------------------


def _next_step_feature_arrays(recordings: Sequence[EEGRecording], seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for rec in recordings:
        X = np.asarray(rec.X, dtype=np.float32)
        if len(X) <= seq_len:
            continue
        for t in range(seq_len, len(X)):
            xs.append(X[t - seq_len:t])
            ys.append(X[t])
    if not xs:
        raise ValueError("No next-step sequences available. Reduce seq_len or provide longer recordings.")
    return np.stack(xs, axis=0).astype(np.float32), np.stack(ys, axis=0).astype(np.float32)


class _LSTMNextStepModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(x)
        return self.head(h[:, -1, :])


class LSTMSequencePredictorDetector:
    """Unsupervised feature-level LSTM next-window predictor.

    The model is trained only on normal historical feature sequences.  At test
    time, a high prediction error means the current EEG feature vector is poorly
    explained by the preceding normal temporal context.  This is usually more
    sensitive at seizure onset than reconstructing the current window itself.
    """

    def __init__(
        self,
        input_dim: int,
        *,
        seq_len: int = 16,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
        lr: float = 1e-3,
        seed: int = 42,
    ):
        self.input_dim = int(input_dim)
        self.seq_len = int(seq_len)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.seed = int(seed)
        self.model = _LSTMNextStepModel(self.input_dim, self.hidden_dim, self.num_layers, self.dropout).to(DEVICE)

    def _set_seed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def fit(self, train_recordings: Sequence[EEGRecording], *, epochs: int = 60, cfg: TrainConfig = TrainConfig()) -> Dict[str, List[float]]:
        self._set_seed()
        X_seq, y = _next_step_feature_arrays(train_recordings, self.seq_len)
        ds = TensorDataset(torch.from_numpy(X_seq), torch.from_numpy(y))
        n_val = max(1, int(round(cfg.val_fraction * len(ds)))) if len(ds) > 1 else 0
        n_train = len(ds) - n_val
        if n_val > 0:
            train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(self.seed))
        else:
            train_ds, val_ds = ds, ds

        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        stopper = EarlyStopper(cfg.patience, cfg.min_epochs)
        hist = {"train": [], "val": []}
        for epoch in tqdm(range(int(epochs)), desc=f"{self.__class__.__name__} Epochs", leave=False, dynamic_ncols=True):
            self.model.train()
            tr = 0.0
            ntr = 0
            for xb, yb in DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True):
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                opt.zero_grad()
                pred = self.model(xb)
                loss = F.mse_loss(pred, yb, reduction="mean")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                tr += float(loss.item()) * xb.shape[0]
                ntr += xb.shape[0]
            tr /= max(ntr, 1)

            self.model.eval()
            va = 0.0
            nva = 0
            with torch.no_grad():
                for xb, yb in DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False):
                    xb = xb.to(DEVICE)
                    yb = yb.to(DEVICE)
                    loss = F.mse_loss(self.model(xb), yb, reduction="mean")
                    va += float(loss.item()) * xb.shape[0]
                    nva += xb.shape[0]
            va /= max(nva, 1)
            hist["train"].append(tr)
            hist["val"].append(va)
            if stopper.step(self.model, va, epoch):
                break
        stopper.restore(self.model)
        return hist

    def score_recordings(self, recordings: Sequence[EEGRecording], *, batch_size: int = 512) -> Dict[str, np.ndarray]:
        self.model.eval()
        out: Dict[str, np.ndarray] = {}
        with torch.no_grad():
            for rec in recordings:
                X = np.asarray(rec.X, dtype=np.float32)
                scores = np.full(len(X), np.nan, dtype=np.float64)
                if len(X) <= self.seq_len:
                    out[rec.name] = scores
                    continue
                seqs = np.stack([X[t - self.seq_len:t] for t in range(self.seq_len, len(X))], axis=0).astype(np.float32)
                tgts = X[self.seq_len:]
                vals: List[np.ndarray] = []
                for i in range(0, len(seqs), batch_size):
                    xb = torch.from_numpy(seqs[i:i + batch_size]).to(DEVICE)
                    yb = torch.from_numpy(tgts[i:i + batch_size]).to(DEVICE)
                    pred = self.model(xb)
                    err = (pred - yb).pow(2).mean(dim=1)
                    vals.append(err.cpu().numpy())
                scores[self.seq_len:] = np.concatenate(vals).astype(np.float64)
                out[rec.name] = scores
        return out


class _SpatialGatingUnit(nn.Module):
    def __init__(self, seq_len: int, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.spatial = nn.Linear(seq_len, seq_len)
        nn.init.zeros_(self.spatial.weight)
        nn.init.ones_(self.spatial.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, S, 2D]
        u, v = x.chunk(2, dim=-1)
        v = self.norm(v)
        v = self.spatial(v.transpose(1, 2)).transpose(1, 2)
        return u * v


class _GMLPBlock(nn.Module):
    def __init__(self, seq_len: int, dim: int, ff_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj_in = nn.Linear(dim, ff_dim * 2)
        self.sgu = _SpatialGatingUnit(seq_len, ff_dim)
        self.proj_out = nn.Linear(ff_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        y = F.gelu(self.proj_in(y))
        y = self.sgu(y)
        y = self.dropout(self.proj_out(y))
        return x + y


class _GMLPNextStepModel(nn.Module):
    def __init__(self, input_dim: int, seq_len: int, hidden_dim: int = 128, depth: int = 2, ff_mult: int = 2, dropout: float = 0.0):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.Sequential(*[
            _GMLPBlock(seq_len, hidden_dim, hidden_dim * ff_mult, dropout=dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.blocks(h)
        # Predict the next window from the last context token after spatial gating.
        return self.head(self.norm(h[:, -1, :]))


class GMLPSequencePredictorDetector:
    """Feature-level gMLP next-window predictor for unsupervised EEG anomaly scoring."""

    def __init__(
        self,
        input_dim: int,
        *,
        seq_len: int = 16,
        hidden_dim: int = 128,
        depth: int = 2,
        ff_mult: int = 2,
        dropout: float = 0.0,
        lr: float = 1e-3,
        seed: int = 42,
    ):
        self.input_dim = int(input_dim)
        self.seq_len = int(seq_len)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.ff_mult = int(ff_mult)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.seed = int(seed)
        self.model = _GMLPNextStepModel(
            self.input_dim, self.seq_len, self.hidden_dim, self.depth, self.ff_mult, self.dropout
        ).to(DEVICE)

    def _set_seed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def fit(self, train_recordings: Sequence[EEGRecording], *, epochs: int = 60, cfg: TrainConfig = TrainConfig()) -> Dict[str, List[float]]:
        self._set_seed()
        X_seq, y = _next_step_feature_arrays(train_recordings, self.seq_len)
        ds = TensorDataset(torch.from_numpy(X_seq), torch.from_numpy(y))
        n_val = max(1, int(round(cfg.val_fraction * len(ds)))) if len(ds) > 1 else 0
        n_train = len(ds) - n_val
        if n_val > 0:
            train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(self.seed))
        else:
            train_ds, val_ds = ds, ds

        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        stopper = EarlyStopper(cfg.patience, cfg.min_epochs)
        hist = {"train": [], "val": []}
        for epoch in tqdm(range(int(epochs)), desc=f"{self.__class__.__name__} Epochs", leave=False, dynamic_ncols=True):
            self.model.train()
            tr = 0.0
            ntr = 0
            for xb, yb in DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True):
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                opt.zero_grad()
                pred = self.model(xb)
                loss = F.mse_loss(pred, yb, reduction="mean")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                tr += float(loss.item()) * xb.shape[0]
                ntr += xb.shape[0]
            tr /= max(ntr, 1)

            self.model.eval()
            va = 0.0
            nva = 0
            with torch.no_grad():
                for xb, yb in DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False):
                    xb = xb.to(DEVICE)
                    yb = yb.to(DEVICE)
                    loss = F.mse_loss(self.model(xb), yb, reduction="mean")
                    va += float(loss.item()) * xb.shape[0]
                    nva += xb.shape[0]
            va /= max(nva, 1)
            hist["train"].append(tr)
            hist["val"].append(va)
            if stopper.step(self.model, va, epoch):
                break
        stopper.restore(self.model)
        return hist

    def score_recordings(self, recordings: Sequence[EEGRecording], *, batch_size: int = 512) -> Dict[str, np.ndarray]:
        self.model.eval()
        out: Dict[str, np.ndarray] = {}
        with torch.no_grad():
            for rec in recordings:
                X = np.asarray(rec.X, dtype=np.float32)
                scores = np.full(len(X), np.nan, dtype=np.float64)
                if len(X) <= self.seq_len:
                    out[rec.name] = scores
                    continue
                seqs = np.stack([X[t - self.seq_len:t] for t in range(self.seq_len, len(X))], axis=0).astype(np.float32)
                tgts = X[self.seq_len:]
                vals: List[np.ndarray] = []
                for i in range(0, len(seqs), batch_size):
                    xb = torch.from_numpy(seqs[i:i + batch_size]).to(DEVICE)
                    yb = torch.from_numpy(tgts[i:i + batch_size]).to(DEVICE)
                    pred = self.model(xb)
                    err = (pred - yb).pow(2).mean(dim=1)
                    vals.append(err.cpu().numpy())
                scores[self.seq_len:] = np.concatenate(vals).astype(np.float64)
                out[rec.name] = scores
        return out



def article_nlae_hidden_dims(input_dim: int, n_hidden_layers: int = 3) -> Tuple[int, ...]:
    """Return symmetric hidden-layer sizes used by the PT-BR NLAE baseline.

    The article evaluates NLAE models with 1 and 3 hidden layers.  For 3 hidden
    layers this produces [ceil(d/2), ceil(d/4), ceil(d/2)].  Odd hidden-layer
    counts above 3 are supported for ablations by continuing the halve-then-
    mirror rule.
    """
    input_dim = int(input_dim)
    n_hidden_layers = int(n_hidden_layers)
    if n_hidden_layers < 1 or n_hidden_layers % 2 != 1:
        raise ValueError("n_hidden_layers must be a positive odd integer, e.g. 1 or 3.")
    encoder_depth = (n_hidden_layers + 1) // 2
    enc: List[int] = []
    cur = input_dim
    for _ in range(encoder_depth):
        cur = max(1, int(math.ceil(cur / 2.0)))
        enc.append(cur)
    dec = enc[:-1][::-1]
    return tuple(enc + dec)


class _ArticleNLAEModel(nn.Module):
    def __init__(self, input_dim: int, n_hidden_layers: int = 3, output_activation: bool = False):
        super().__init__()
        hidden_dims = article_nlae_hidden_dims(input_dim, n_hidden_layers)
        layers: List[nn.Module] = []
        prev = int(input_dim)
        for h in hidden_dims:
            layers.append(nn.Linear(prev, int(h)))
            layers.append(nn.Sigmoid())
            prev = int(h)
        layers.append(nn.Linear(prev, int(input_dim)))
        if output_activation:
            layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ArticleNLAEDetector:
    """PT-BR article-style nonlinear MLP autoencoder detector.

    It uses logistic hidden activations and reconstruction MSE scores.  The
    outer experiment runner is responsible for applying the article's threshold
    rule, usually the 98th percentile of training reconstruction errors.
    """

    def __init__(
        self,
        input_dim: int,
        *,
        n_hidden_layers: int = 3,
        lr: float = 1e-3,
        output_activation: bool = False,
        seed: int = 42,
    ):
        self.input_dim = int(input_dim)
        self.n_hidden_layers = int(n_hidden_layers)
        self.lr = float(lr)
        self.output_activation = bool(output_activation)
        self.seed = int(seed)
        self.model = _ArticleNLAEModel(
            self.input_dim,
            n_hidden_layers=self.n_hidden_layers,
            output_activation=self.output_activation,
        ).to(DEVICE)

    def _set_seed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def fit(self, train_recordings: Sequence[EEGRecording], *, epochs: int = 100, cfg: TrainConfig = TrainConfig()) -> Dict[str, List[float]]:
        self._set_seed()
        X = _stack_recording_windows(
            train_recordings,
            max_windows=cfg.max_train_windows,
            seed=self.seed,
            dtype=np.float32,
        )
        ds = TensorDataset(torch.from_numpy(X))
        n_val = max(1, int(round(cfg.val_fraction * len(ds)))) if len(ds) > 1 and cfg.val_fraction > 0 else 0
        n_train = len(ds) - n_val
        if n_val > 0:
            train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(self.seed))
        else:
            train_ds, val_ds = ds, ds

        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        stopper = EarlyStopper(cfg.patience, cfg.min_epochs)
        hist = {"train": [], "val": []}

        for epoch in tqdm(range(int(epochs)), desc=f"{self.__class__.__name__} Epochs", leave=False, dynamic_ncols=True):
            self.model.train()
            tr = 0.0
            ntr = 0
            for (xb,) in DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True):
                xb = xb.to(DEVICE)
                opt.zero_grad()
                loss = F.mse_loss(self.model(xb), xb, reduction="mean")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                tr += float(loss.item()) * xb.shape[0]
                ntr += xb.shape[0]
            tr /= max(ntr, 1)

            self.model.eval()
            va = 0.0
            nva = 0
            with torch.no_grad():
                for (xb,) in DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False):
                    xb = xb.to(DEVICE)
                    loss = F.mse_loss(self.model(xb), xb, reduction="mean")
                    va += float(loss.item()) * xb.shape[0]
                    nva += xb.shape[0]
            va /= max(nva, 1)
            hist["train"].append(tr)
            hist["val"].append(va)
            if stopper.step(self.model, va, epoch):
                break
        stopper.restore(self.model)
        return hist

    def score_recordings(self, recordings: Sequence[EEGRecording], *, batch_size: int = 512) -> Dict[str, np.ndarray]:
        self.model.eval()
        out: Dict[str, np.ndarray] = {}
        with torch.no_grad():
            for rec in recordings:
                X = np.asarray(rec.X, dtype=np.float32)
                vals: List[np.ndarray] = []
                for i in range(0, len(X), batch_size):
                    xb = torch.from_numpy(X[i:i + batch_size]).to(DEVICE)
                    err = (self.model(xb) - xb).pow(2).mean(dim=1)
                    vals.append(err.cpu().numpy())
                out[rec.name] = np.concatenate(vals).astype(np.float64) if vals else np.empty(0, dtype=np.float64)
        return out


class _MLPAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Sequence[int] = (128, 64), dropout: float = 0.0):
        super().__init__()
        enc: List[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            enc += [nn.Linear(prev, int(h)), nn.ReLU()]
            if dropout > 0:
                enc.append(nn.Dropout(dropout))
            prev = int(h)
        dec: List[nn.Module] = []
        for h in list(hidden_dims[:-1])[::-1]:
            dec += [nn.Linear(prev, int(h)), nn.ReLU()]
            if dropout > 0:
                dec.append(nn.Dropout(dropout))
            prev = int(h)
        dec += [nn.Linear(prev, input_dim)]
        self.net = nn.Sequential(*(enc + dec))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AutoencoderDetector:
    """Feature-level MLP autoencoder baseline using reconstruction MSE."""

    def __init__(
        self,
        input_dim: int,
        *,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.0,
        lr: float = 1e-3,
        seed: int = 42,
    ):
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.seed = int(seed)
        self.model = _MLPAutoencoder(self.input_dim, self.hidden_dims, self.dropout).to(DEVICE)

    def _set_seed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def fit(self, train_recordings: Sequence[EEGRecording], *, epochs: int = 60, cfg: TrainConfig = TrainConfig()) -> Dict[str, List[float]]:
        self._set_seed()
        X = _stack_recording_windows(
            train_recordings,
            max_windows=cfg.max_train_windows,
            seed=self.seed,
            dtype=np.float32,
        )
        ds = TensorDataset(torch.from_numpy(X))
        n_val = max(1, int(round(cfg.val_fraction * len(ds)))) if len(ds) > 1 else 0
        n_train = len(ds) - n_val
        if n_val > 0:
            train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(self.seed))
        else:
            train_ds, val_ds = ds, ds
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        stopper = EarlyStopper(cfg.patience, cfg.min_epochs)
        hist = {"train": [], "val": []}
        for epoch in tqdm(range(int(epochs)), desc=f"{self.__class__.__name__} Epochs", leave=False, dynamic_ncols=True):
            self.model.train()
            tr = 0.0; ntr = 0
            for (xb,) in DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True):
                xb = xb.to(DEVICE)
                opt.zero_grad()
                loss = F.mse_loss(self.model(xb), xb, reduction="mean")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                tr += float(loss.item()) * xb.shape[0]; ntr += xb.shape[0]
            tr /= max(ntr, 1)
            self.model.eval()
            va = 0.0; nva = 0
            with torch.no_grad():
                for (xb,) in DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False):
                    xb = xb.to(DEVICE)
                    loss = F.mse_loss(self.model(xb), xb, reduction="mean")
                    va += float(loss.item()) * xb.shape[0]; nva += xb.shape[0]
            va /= max(nva, 1)
            hist["train"].append(tr); hist["val"].append(va)
            if stopper.step(self.model, va, epoch):
                break
        stopper.restore(self.model)
        return hist

    def score_recordings(self, recordings: Sequence[EEGRecording], *, batch_size: int = 512) -> Dict[str, np.ndarray]:
        self.model.eval()
        out: Dict[str, np.ndarray] = {}
        with torch.no_grad():
            for rec in recordings:
                X = np.asarray(rec.X, dtype=np.float32)
                vals: List[np.ndarray] = []
                for i in range(0, len(X), batch_size):
                    xb = torch.from_numpy(X[i:i + batch_size]).to(DEVICE)
                    err = (self.model(xb) - xb).pow(2).mean(dim=1)
                    vals.append(err.cpu().numpy())
                out[rec.name] = np.concatenate(vals).astype(np.float64) if vals else np.empty(0, dtype=np.float64)
        return out


class VAEDetector:
    """Feature-level VAE baseline with reconstruction/ELBO-style scores."""

    def __init__(
        self,
        input_dim: int,
        *,
        latent_dim: int = 16,
        hidden_dims: Sequence[int] = (128, 64),
        beta: float = 1e-3,
        lr: float = 1e-3,
        seed: int = 42,
    ):
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.beta = float(beta)
        self.lr = float(lr)
        self.seed = int(seed)
        self.model = VAE(self.input_dim, self.latent_dim, self.hidden_dims).to(DEVICE)

    def _set_seed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _loss_components(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xhat, mu, logvar = self.model(x)
        recon_vec = (xhat - x).pow(2).mean(dim=1)
        kl_vec = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        loss = (recon_vec + self.beta * kl_vec).mean()
        return loss, recon_vec, kl_vec

    def fit(self, train_recordings: Sequence[EEGRecording], *, epochs: int = 60, cfg: TrainConfig = TrainConfig()) -> Dict[str, List[float]]:
        self._set_seed()
        X = _stack_recording_windows(
            train_recordings,
            max_windows=cfg.max_train_windows,
            seed=self.seed,
            dtype=np.float32,
        )
        ds = TensorDataset(torch.from_numpy(X))
        n_val = max(1, int(round(cfg.val_fraction * len(ds)))) if len(ds) > 1 else 0
        n_train = len(ds) - n_val
        if n_val > 0:
            train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(self.seed))
        else:
            train_ds, val_ds = ds, ds
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        stopper = EarlyStopper(cfg.patience, cfg.min_epochs)
        hist = {"train": [], "val": []}
        for epoch in tqdm(range(int(epochs)), desc=f"{self.__class__.__name__} Epochs", leave=False, dynamic_ncols=True):
            self.model.train()
            tr = 0.0; ntr = 0
            for (xb,) in DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True):
                xb = xb.to(DEVICE)
                opt.zero_grad()
                loss, _, _ = self._loss_components(xb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                tr += float(loss.item()) * xb.shape[0]; ntr += xb.shape[0]
            tr /= max(ntr, 1)
            self.model.eval()
            va = 0.0; nva = 0
            with torch.no_grad():
                for (xb,) in DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False):
                    xb = xb.to(DEVICE)
                    loss, _, _ = self._loss_components(xb)
                    va += float(loss.item()) * xb.shape[0]; nva += xb.shape[0]
            va /= max(nva, 1)
            hist["train"].append(tr); hist["val"].append(va)
            if stopper.step(self.model, va, epoch):
                break
        stopper.restore(self.model)
        return hist

    def score_recordings(
        self,
        recordings: Sequence[EEGRecording],
        *,
        score_type: Literal["recon_mse", "kl", "elbo"] = "recon_mse",
        batch_size: int = 512,
    ) -> Dict[str, np.ndarray]:
        self.model.eval()
        out: Dict[str, np.ndarray] = {}
        with torch.no_grad():
            for rec in recordings:
                X = np.asarray(rec.X, dtype=np.float32)
                vals: List[np.ndarray] = []
                for i in range(0, len(X), batch_size):
                    xb = torch.from_numpy(X[i:i + batch_size]).to(DEVICE)
                    _, recon, kl = self._loss_components(xb)
                    if score_type == "recon_mse":
                        s = recon
                    elif score_type == "kl":
                        s = kl
                    elif score_type == "elbo":
                        s = recon + self.beta * kl
                    else:
                        raise ValueError(f"Unknown score_type={score_type!r}")
                    vals.append(s.cpu().numpy())
                out[rec.name] = np.concatenate(vals).astype(np.float64) if vals else np.empty(0, dtype=np.float64)
        return out

def flatten_scores(scores_by_record: Dict[str, np.ndarray]) -> np.ndarray:
    vals = [np.asarray(v, dtype=np.float64).reshape(-1) for v in scores_by_record.values()]
    flat = np.concatenate(vals) if vals else np.array([], dtype=np.float64)
    return flat[np.isfinite(flat)]


def empirical_upper_quantile(scores: np.ndarray, alpha: float = 1e-3) -> float:
    x = np.asarray(scores, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("No finite scores available for threshold fitting.")
    return float(np.quantile(x, 1.0 - alpha))


def _moving_block_bootstrap_sample(x: np.ndarray, block_size: int, rng: np.random.Generator) -> np.ndarray:
    n = len(x)
    if n == 0:
        return x
    if block_size <= 1:
        idx = rng.integers(0, n, size=n)
        return x[idx]
    starts = rng.integers(0, max(1, n - block_size + 1), size=int(np.ceil(n / block_size)))
    blocks = [x[s:s + block_size] for s in starts]
    return np.concatenate(blocks)[:n]


def _bootstrap_samples(x: np.ndarray, n_boot: int, block_size: int | None, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("No finite scores available for bootstrap threshold fitting.")
    return [
        _moving_block_bootstrap_sample(x, block_size or 1, rng)
        for _ in range(int(n_boot))
    ]


def bootstrap_upper_threshold(
    scores: np.ndarray,
    *,
    alpha: float = 1e-3,
    n_boot: int = 1000,
    block_size: int | None = None,
    aggregate: Literal["mean", "median"] = "median",
    seed: int = 42,
) -> float:
    thresholds = [
        float(np.quantile(xb, 1.0 - alpha))
        for xb in _bootstrap_samples(scores, n_boot=n_boot, block_size=block_size, seed=seed)
    ]
    return float(np.mean(thresholds) if aggregate == "mean" else np.median(thresholds))


def boxplot_upper_threshold(scores: np.ndarray, *, boxplot_w: float = 1.5) -> float:
    x = np.asarray(scores, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("No finite scores available for threshold fitting.")
    q1, q3 = np.quantile(x, [0.25, 0.75])
    return float(q3 + boxplot_w * (q3 - q1))


def bootstrap_boxplot_upper_threshold(
    scores: np.ndarray,
    *,
    n_boot: int = 1000,
    block_size: int | None = None,
    boxplot_w: float = 1.5,
    aggregate: Literal["mean", "median"] = "median",
    seed: int = 42,
) -> float:
    thresholds = [
        boxplot_upper_threshold(xb, boxplot_w=boxplot_w)
        for xb in _bootstrap_samples(scores, n_boot=n_boot, block_size=block_size, seed=seed)
    ]
    return float(np.mean(thresholds) if aggregate == "mean" else np.median(thresholds))


def boopi_upper_threshold(
    scores: np.ndarray,
    *,
    alpha: float = 1e-3,
    n_boot: int = 1000,
    block_size: int | None = None,
    aggregate: Literal["mean", "median"] = "median",
    seed: int = 42,
) -> float:
    uppers = [
        float(np.quantile(xb, 1.0 - alpha / 2.0))
        for xb in _bootstrap_samples(scores, n_boot=n_boot, block_size=block_size, seed=seed)
    ]
    return float(np.mean(uppers) if aggregate == "mean" else np.median(uppers))


def boopi_interval(
    scores: np.ndarray,
    *,
    alpha: float = 1e-3,
    n_boot: int = 1000,
    block_size: int | None = None,
    aggregate: Literal["mean", "median"] = "median",
    seed: int = 42,
) -> Tuple[float, float]:
    samples = _bootstrap_samples(scores, n_boot=n_boot, block_size=block_size, seed=seed)
    lowers = [float(np.quantile(xb, alpha / 2.0)) for xb in samples]
    uppers = [float(np.quantile(xb, 1.0 - alpha / 2.0)) for xb in samples]
    agg = np.mean if aggregate == "mean" else np.median
    return float(agg(lowers)), float(agg(uppers))


def barreto_upper_threshold(
    scores: np.ndarray,
    *,
    method: Literal["pvalue", "boxplot"] = "pvalue",
    alpha: float = 1e-3,
    n_boot: int = 1000,
    block_size: int | None = None,
    boxplot_w: float = 1.5,
    aggregate: Literal["mean", "median"] = "median",
    seed: int = 42,
) -> float:
    """Backward-compatible aliases for the older Barreto-style names."""
    if method == "pvalue":
        return bootstrap_upper_threshold(
            scores, alpha=alpha, n_boot=n_boot, block_size=block_size,
            aggregate=aggregate, seed=seed,
        )
    if method == "boxplot":
        return bootstrap_boxplot_upper_threshold(
            scores, n_boot=n_boot, block_size=block_size, boxplot_w=boxplot_w,
            aggregate=aggregate, seed=seed,
        )
    raise ValueError(method)


def calibrate_thresholds(
    train_scores_by_record: Dict[str, np.ndarray],
    *,
    alpha: float = 1e-3,
    n_boot: int = 1000,
    block_size: int | None = None,
    boxplot_w: float = 1.5,
    seed: int = 42,
    include_legacy_aliases: bool = False,
) -> Dict[str, float]:
    """Return the nonparametric upper-tail threshold family.

    New method names are used by default.  Set ``include_legacy_aliases=True``
    only if older notebooks still expect ``quantile`` / ``barreto_*`` names.
    """
    z = flatten_scores(train_scores_by_record)
    out = {
        "empirical_upper": empirical_upper_quantile(z, alpha=alpha),
        "bootstrap_upper": bootstrap_upper_threshold(z, alpha=alpha, n_boot=n_boot, block_size=block_size, seed=seed),
        "boopi_upper": boopi_upper_threshold(z, alpha=alpha, n_boot=n_boot, block_size=block_size, seed=seed),
        "boxplot_upper": boxplot_upper_threshold(z, boxplot_w=boxplot_w),
        "bootstrap_boxplot_upper": bootstrap_boxplot_upper_threshold(
            z, n_boot=n_boot, block_size=block_size, boxplot_w=boxplot_w, seed=seed,
        ),
    }
    if include_legacy_aliases:
        out.update({
            "quantile": out["empirical_upper"],
            "barreto_pvalue": out["bootstrap_upper"],
            "barreto_boxplot": out["bootstrap_boxplot_upper"],
        })
    return out
