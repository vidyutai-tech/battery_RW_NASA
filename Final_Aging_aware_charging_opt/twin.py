"""Battery digital twin: frozen checkpoint, closed-loop step, OCV lookup.

Training and fine-tuning are not included. Checkpoints are the inherited
RW9 source twin and the RW10–RW12 fine-tunes listed in ``config.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from config import OCV_NPZ, Paths

import torch
import torch.nn as nn

# The architecture is a copy of ``rw_transfer.models.digital_twin.BatteryDigitalTwin``
# (v9 Transformer decoder); the checkpoints are listed in ``config.CHECKPOINTS``.


class BatteryDigitalTwin(nn.Module):
    """v9-style twin: 3-scalar initial state (age, V0, T0), no ambient."""

    def __init__(
        self,
        seq_len: int = 150,
        d_model: int = 150,
        nhead: int = 20,
        num_layers: int = 1,
        dropout: float = 0.1,
        temp_delta_scale: float = 0.1,
        author_style: bool = True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dropout = dropout
        self.temp_delta_scale = float(temp_delta_scale)
        self.author_style = bool(author_style)
        full_dim = 2 * d_model
        if full_dim % nhead != 0:
            raise ValueError(f"Decoder d_model*2 ({full_dim}) must be divisible by nhead ({nhead})")

        self.linear_in = nn.Linear(5, d_model)
        self.linear_in_1 = nn.Linear(d_model, d_model)
        self.positional_encoding = nn.Parameter(torch.zeros(seq_len, d_model))
        nn.init.trunc_normal_(self.positional_encoding, std=0.02)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=full_dim, nhead=nhead, dropout=dropout, batch_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.linear_out1 = nn.Linear(full_dim, 5 * 2)
        self.linear_out2 = nn.Linear(5 * 2, 2 * 2)
        self.linear_out3 = nn.Linear(2 * 2, 2)
        self.gelu = nn.GELU()
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def _causal_mask(size: int, device: torch.device) -> torch.Tensor:
        return nn.Transformer.generate_square_subsequent_mask(size, device=device)

    def forward(
        self,
        age: torch.Tensor,
        v0: torch.Tensor,
        t0: torch.Tensor,
        current_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, steps = current_seq.shape
        initial_state = torch.stack([age, v0, t0], dim=-1)
        scaled_state = initial_state.clone()
        scaled_state[:, 1] = scaled_state[:, 1] / 3.0
        scaled_state[:, 2] = scaled_state[:, 2] / 30.0

        actions = (current_seq / 5.0).unsqueeze(-1)
        actions_delta = actions.clone()
        actions_delta[:, :-1, :] = actions[:, :-1, :] - actions[:, 1:, :]
        actions_delta[:, -1, :] = 0.0

        state_repeated = scaled_state.unsqueeze(1).expand(batch_size, steps, 3)
        transformer_input = torch.cat([state_repeated, actions, actions_delta], dim=-1)
        if self.author_style:
            transformer_input = self.linear_in_1(self.linear_in(transformer_input))
        else:
            transformer_input = self.gelu(
                self.linear_in_1(self.gelu(self.linear_in(transformer_input)))
            )

        pos_encoding = self.positional_encoding[:steps].unsqueeze(0).expand(batch_size, -1, -1)
        transformer_input = torch.cat([transformer_input, pos_encoding], dim=-1)
        tgt_mask = self._causal_mask(steps, transformer_input.device)
        transformer_output = self.transformer_decoder(
            transformer_input, transformer_input, tgt_mask=tgt_mask,
        )
        residual = self.gelu(self.linear_out1(transformer_output))
        residual = self.gelu(self.linear_out2(residual))
        residual = self.linear_out3(residual)

        base_voltage = initial_state[:, 1].unsqueeze(1).expand(batch_size, steps)
        base_temperature = initial_state[:, 2].unsqueeze(1).expand(batch_size, steps)
        voltage = base_voltage + residual[:, :, 0]
        temperature = base_temperature + residual[:, :, 1] * self.temp_delta_scale
        return voltage, temperature

    @torch.no_grad()
    def predict_window(
        self, relative_age: float, v0: float, t0: float, currents: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """One full training-layout window (``rw_transfer.data.windows``).

        ``v0``/``t0`` are the measured values at the window's first sample and
        ``currents`` are the ``seq_len`` currents from that sample on (A, < 0 on
        charge). Returns the ``seq_len`` voltages and temperatures of the same
        samples, so output 0 is the first sample itself. The decoder's
        cross-attention sees the whole window at once, so every slot must hold
        a real (or planned) current: a zero-padded tail would read as rest.
        """
        cur = np.asarray(currents, dtype=np.float32)
        if cur.shape != (self.seq_len,):
            raise ValueError(f"expected {self.seq_len} currents, got shape {cur.shape}")
        self.eval()
        device = next(self.parameters()).device
        voltage, temperature = self.forward(
            torch.tensor([relative_age], dtype=torch.float32, device=device),
            torch.tensor([v0], dtype=torch.float32, device=device),
            torch.tensor([t0], dtype=torch.float32, device=device),
            torch.from_numpy(cur[np.newaxis]).to(device),
        )
        return voltage[0].cpu().numpy(), temperature[0].cpu().numpy()


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_twin(checkpoint: Path, device: str = "auto") -> BatteryDigitalTwin:
    """Load an inherited checkpoint without the training trainer class."""
    dev = resolve_device(device)
    ckpt = torch.load(Path(checkpoint), map_location=dev, weights_only=False)
    model = BatteryDigitalTwin(
        seq_len=int(ckpt.get("seq_len", 150)),
        d_model=int(ckpt.get("twin_d_model", 150)),
        nhead=int(ckpt.get("twin_nhead", 20)),
        num_layers=int(ckpt.get("twin_num_layers", 1)),
        dropout=float(ckpt.get("twin_dropout", 0.1)),
        temp_delta_scale=float(ckpt.get("temp_delta_scale", 0.1)),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_bdt(checkpoint: str | Path, device: str = "auto"):
    """Simulator twin for ``checkpoint``: ``FrozenBDT`` or ``twin_physics.PhysicsTwinBDT``."""
    ckpt = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    if ckpt.get("physics_twin"):
        from voltage_twin.twin_physics import PhysicsTwinBDT
        return PhysicsTwinBDT(checkpoint, device=device)
    return FrozenBDT(checkpoint, device=device)


class FrozenBDT:
    """Closed-loop wrapper used by the charging simulator."""

    predicts_temperature = True

    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        self.checkpoint = Path(checkpoint)
        self.model = load_twin(self.checkpoint, device=device)
        self.device = next(self.model.parameters()).device
        self.seq_len = self.model.seq_len

    # ── closed-loop rollout in anchored training windows ──────────────────
    #
    # The twins were trained on 150-sample (150 s) windows laid out as in
    # rw_transfer.data.windows: V0, T0 = the window's first sample, input = the
    # 150 currents from that sample on, target = the 150 voltages and
    # temperatures of the same samples. The rollout keeps that layout:
    #
    #   * A window opens on the last simulated sample: V0, T0 = its values,
    #     slot 0 = the current applied at it (``state["i_last"]``, 0 A at the
    #     start of a session, which begins at rest). Slots 1..149 are new
    #     samples, so one window yields 149 new samples.
    #   * Every call re-runs the twin over the whole window: the currents
    #     already applied in it, then the new current held to the window's end
    #     (the plan if nothing changes). Only the new block's samples are kept;
    #     samples already emitted are never rewritten.
    #   * When the window is full, the next call opens a new one.
    #
    # The open window travels in ``state["twin_window"]``.

    def window_room(self, state: Dict[str, object]) -> int:
        """New samples left in the open window (``seq_len - 1`` when a new one would open)."""
        win = state.get("twin_window")
        if not win or len(win["i"]) >= self.seq_len:
            return self.seq_len - 1
        return self.seq_len - len(win["i"])

    def step_profile(
        self,
        state: Dict[str, object],
        currents: np.ndarray,
        v_ceiling: float = float("inf"),
    ) -> Tuple[Dict[str, object], np.ndarray, np.ndarray, bool]:
        """Advance by ``currents`` (A per 1 s sample, < 0 on charge).

        ``len(currents)`` must fit in the open window (``window_room``). The
        trajectory is cut before the first sample at or above ``v_ceiling``;
        ``terminated`` is True when that happened. Nothing in ``state`` changes
        when no sample is kept.
        """
        cur = np.asarray(currents, dtype=np.float64).reshape(-1)
        n = int(cur.size)
        if not 0 < n <= self.window_room(state):
            raise ValueError(f"block of {n} samples does not fit the open twin window")
        win = state.get("twin_window")
        if not win or len(win["i"]) >= self.seq_len:
            win = {"v0": float(state["v0"]), "t0": float(state["t0"]),
                   "i": [float(state.get("i_last", 0.0))]}
        k = len(win["i"])
        window = np.concatenate([win["i"], cur, np.full(self.seq_len - k - n, cur[-1])])
        v_win, t_win = self.model.predict_window(float(state["age"]), win["v0"], win["t0"], window)
        v_traj = v_win[k:k + n].astype(np.float64)
        t_traj = t_win[k:k + n].astype(np.float64)
        over = np.flatnonzero(v_traj >= v_ceiling)
        terminated = bool(over.size)
        if terminated:
            cut = int(over[0])
            v_traj, t_traj = v_traj[:cut], t_traj[:cut]
        kept = int(v_traj.size)
        next_state = dict(state)
        if kept:
            next_state["v0"] = float(v_traj[-1])
            next_state["t0"] = float(t_traj[-1])
            next_state["i_last"] = float(cur[kept - 1])
            next_state["twin_window"] = {"v0": win["v0"], "t0": win["t0"],
                                         "i": list(win["i"]) + cur[:kept].tolist()}
        return next_state, v_traj, t_traj, terminated

    def single_step(
        self,
        state: Dict[str, object],
        action_a: float,
        n_steps: int,
        v_ceiling: float = 4.2,
    ) -> Tuple[Dict[str, object], np.ndarray, np.ndarray, bool]:
        """``n_steps`` samples at constant ``action_a``; see ``step_profile``.

        Samples at or above ``v_ceiling`` are dropped: the caller steps the
        current down instead of letting the voltage cross the limit.
        """
        return self.step_profile(state, np.full(int(n_steps), float(action_a)), v_ceiling)

    @torch.no_grad()
    def predict_windows(self, X: np.ndarray, batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray]:
        """Batched window inference. ``X`` is ``[N, 3+seq_len]`` = age, V0, T0, I[0:T]."""
        self.model.eval()
        x = np.asarray(X, dtype=np.float32)
        if x.size == 0:
            return np.empty((0, self.seq_len)), np.empty((0, self.seq_len))
        v_parts, t_parts = [], []
        for i in range(0, x.shape[0], int(batch_size)):
            xb = x[i : i + int(batch_size)]
            age = torch.tensor(xb[:, 0], device=self.device, dtype=torch.float32)
            v0 = torch.tensor(xb[:, 1], device=self.device, dtype=torch.float32)
            t0 = torch.tensor(xb[:, 2], device=self.device, dtype=torch.float32)
            curr = torch.tensor(xb[:, 3:], device=self.device, dtype=torch.float32)
            v_hat, t_hat = self.model(age, v0, t0, curr)
            v_parts.append(v_hat.detach().cpu().numpy())
            t_parts.append(t_hat.detach().cpu().numpy())
        return np.concatenate(v_parts, axis=0), np.concatenate(t_parts, axis=0)

@dataclass
class OcvCurve:
    """Monotone OCV-SOC relation fitted from a near-equilibrium sweep."""

    soc_grid: np.ndarray       # increasing in [0, 1]
    ocv_grid: np.ndarray       # increasing voltage [V]
    source_step_index: int
    n_raw_points: int
    v_min: float
    v_max: float

    def soc_from_voltage(self, v: float | np.ndarray) -> np.ndarray:
        """Invert the curve; clamped outside the fitted voltage range."""
        vv = np.clip(np.asarray(v, dtype=np.float64), self.v_min, self.v_max)
        return np.clip(np.interp(vv, self.ocv_grid, self.soc_grid), 0.0, 1.0)

    def voltage_from_soc(self, soc: float | np.ndarray) -> np.ndarray:
        ss = np.clip(np.asarray(soc, dtype=np.float64), 0.0, 1.0)
        return np.interp(ss, self.soc_grid, self.ocv_grid)

    def nominal_voltage(self) -> float:
        """Mean OCV over the 10-90 % SOC working window."""
        s = np.linspace(0.1, 0.9, 81)
        return float(np.mean(self.voltage_from_soc(s)))

    @classmethod
    def from_npz(cls, path: Path, cell: str) -> "OcvCurve":
        blob = np.load(Path(path))
        soc = np.asarray(blob[f"{cell.upper()}_soc"], dtype=np.float64)
        ocv = np.asarray(blob[f"{cell.upper()}_ocv"], dtype=np.float64)
        return cls(
            soc_grid=soc, ocv_grid=ocv,
            source_step_index=-1, n_raw_points=int(soc.size),
            v_min=float(ocv[0]), v_max=float(ocv[-1]),
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "source_step_index": self.source_step_index,
            "n_raw_points": self.n_raw_points,
            "n_grid_points": int(self.soc_grid.size),
            "v_min": self.v_min,
            "v_max": self.v_max,
            "nominal_voltage_v": self.nominal_voltage(),
        }


def load_ocv(cell: str) -> OcvCurve:
    path = Path(OCV_NPZ)
    if not path.is_file():
        raise FileNotFoundError(path)
    return OcvCurve.from_npz(path, cell)


def main() -> int:
    paths = Paths.load()
    for cell in paths.cells:
        bdt_wrap = load_bdt(paths.checkpoint(cell), device="auto")
        ocv = load_ocv(cell)
        v0 = float(np.asarray(ocv.voltage_from_soc(0.2)).reshape(-1)[0])
        n_param = sum(p.numel() for p in bdt_wrap.model.parameters())
        print(
            f"{cell}  {type(bdt_wrap).__name__}  device={bdt_wrap.device}  eval={not bdt_wrap.model.training}  "
            f"params={n_param}  V0(SOC=0.2)={v0:.4f} V",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
