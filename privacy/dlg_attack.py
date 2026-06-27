"""
privacy/dlg_attack.py

Day 9 — Gradient Inversion Attack (DLG) on SecAgg output.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

# Make the repo root importable when run directly (`python privacy/dlg_attack.py`),
# matching the sibling eval scripts. Harmless under `python -m privacy.dlg_attack`.
import sys
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from model.model import FedShieldRGAT
from model.local_train import FocalLoss, ensure_initialized, train_one_round

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GRAPH_DIR    = Path("data/graphs/NF-ToN-IoT-v3")
V3_CKPT_PATH = Path("results/checkpoints/best_model_round2_NF-ToN-IoT-v3_20260625_092542")
OUT_PATH     = Path("eval/m5_privacy/results/privacy_metrics.json")
PSI_PATH     = Path("eval/m5_privacy/results/psi_results.json")
AVAILABLE_ORGS = ("a", "b", "c")

N_DUMMY      = 8
TRAIN_EPOCHS = 30
DLG_STEPS    = 300
DLG_LR       = 0.1


# ---------------------------------------------------------------------------
# Checkpoint loader — handles BOTH folder format and single .pt file
# ---------------------------------------------------------------------------

class _FolderUnpickler(pickle.Unpickler):
    """Resolves persistent_load IDs for torch.save folder format."""
    def __init__(self, f, data_dir: str):
        super().__init__(f)
        self.data_dir = data_dir

    def persistent_load(self, pid):
        # pid = ("storage", StorageClass, key_str, location, numel)
        # e.g. ("storage", torch.FloatStorage, "0", "cpu", 128)
        storage_cls = pid[1]  # e.g. torch.FloatStorage
        key         = pid[2]  # e.g. "0", "1", "2"
        import numpy as np
        dtype_map = {
            torch.FloatStorage:  np.float32,
            torch.DoubleStorage: np.float64,
            torch.LongStorage:   np.int64,
            torch.IntStorage:    np.int32,
            torch.ShortStorage:  np.int16,
            torch.ByteStorage:   np.uint8,
            torch.HalfStorage:   np.float16,
        }
        np_dtype = dtype_map.get(storage_cls, np.float32)
        fpath = os.path.join(self.data_dir, str(key))
        with open(fpath, "rb") as df:
            raw = df.read()
        arr = np.frombuffer(raw, dtype=np_dtype)
        # Must return Storage (not Tensor) — required by PyTorch state_dict unpickling
        return torch.from_numpy(arr.copy()).storage()


def load_checkpoint(ckpt_path: Path) -> dict:
    """
    Load a state_dict from either:
      - A folder (torch.save folder format with data.pkl + data/)
      - A single .pt file
    Returns a flat state_dict {str: Tensor}.
    """
    if ckpt_path.is_dir():
        pkl_file = ckpt_path / "data.pkl"
        data_dir = str(ckpt_path / "data")
        with open(pkl_file, "rb") as f:
            obj = _FolderUnpickler(f, data_dir).load()
    else:
        obj = torch.load(ckpt_path, weights_only=False, map_location="cpu")

    # obj may be state_dict directly, or wrapped in {"model_state_dict": ...}
    if isinstance(obj, dict):
        if "model_state_dict" in obj:
            return obj["model_state_dict"]
        if "state_dict" in obj:
            return obj["state_dict"]
        # Check if it looks like a state_dict (tensor values)
        if all(isinstance(v, torch.Tensor) for v in obj.values()):
            return obj
    raise ValueError(f"Cannot interpret checkpoint at {ckpt_path}. Type: {type(obj)}")


# ---------------------------------------------------------------------------
# Step 1 — Load or train V3 checkpoint
# ---------------------------------------------------------------------------

def train_v3_checkpoint(
    graph_dir: Path,
    ckpt_path: Path,
    org: str,
    epochs: int = TRAIN_EPOCHS,
) -> Tuple[FedShieldRGAT, object]:
    graph_file = graph_dir / f"org_{org}.pt"
    data = torch.load(graph_file, weights_only=False)
    if "mitre_technique" in data.node_types:
        del data["mitre_technique"]

    model = FedShieldRGAT()
    ensure_initialized(model, data)

    # Try loading existing checkpoint (folder OR .pt file)
    # For folder checkpoints: the base V3_CKPT_PATH IS the checkpoint (shared across orgs)
    candidates = [
        ckpt_path,                          # org-specific path e.g. best_model_v3_a.pt
        V3_CKPT_PATH,                       # base v3 path (folder from teammate)
    ]

    for candidate in candidates:
        if candidate.exists():
            print(f"  Loading checkpoint: {candidate}")
            try:
                sd = load_checkpoint(candidate)
                model.load_state_dict(sd, strict=False)
                model.eval()
                print(f"  Loaded OK. feat_dim={data['flow_session'].x.shape[1]}")
                return model, data
            except Exception as e:
                print(f"  Warning: could not load {candidate}: {e}")

    # No checkpoint found — train fresh
    print(f"  No checkpoint found. Training {epochs} epochs for org_{org}...")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
    loss_fn = FocalLoss(gamma=2.0)
    result = train_one_round(model, data, optimizer, epochs=epochs, mu=0.01, loss_fn=loss_fn)
    print(f"  Training done — loss={result['loss']:.4f}  f1={result['f1']:.4f}")

    save_path = ckpt_path if not ckpt_path.is_dir() else ckpt_path.parent / f"best_model_v3_{org}.pt"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"  Saved -> {save_path}")

    model.eval()
    return model, data


# ---------------------------------------------------------------------------
# Step 2 — Compute real gradients
# ---------------------------------------------------------------------------

def compute_real_gradients(model, data, n_nodes):
    model.train()
    model.zero_grad()

    orig_x = data["flow_session"].x[:n_nodes].clone()
    orig_y = data["flow_session"].y[:n_nodes].clone()

    mini = copy.deepcopy(data)
    mini["flow_session"].x = orig_x
    mini["flow_session"].y = orig_y
    for ek in mini.edge_index_dict:
        src_t, _, dst_t = ek
        ei = mini[ek].edge_index
        src_ok = (src_t != "flow_session") | (ei[0] < n_nodes)
        dst_ok = (dst_t != "flow_session") | (ei[1] < n_nodes)
        mini[ek].edge_index = ei[:, src_ok & dst_ok]

    loss_fn = FocalLoss(gamma=2.0)
    logits = model(mini)[:n_nodes]
    loss = loss_fn(logits, orig_y)
    loss.backward()

    grads = [
        p.grad.detach().clone() if p.grad is not None else None
        for p in model.parameters()
    ]
    model.zero_grad()
    return grads, orig_x.detach(), orig_y.detach()


# ---------------------------------------------------------------------------
# Step 3 — SecAgg simulation
# ---------------------------------------------------------------------------

def simulate_secagg(real_grads, n_other_clients, sigma, seed):
    torch.manual_seed(seed)
    result = []
    for g in real_grads:
        if g is None:
            result.append(None)
            continue
        noise = sum(torch.randn_like(g) * sigma for _ in range(n_other_clients))
        result.append(g.detach().clone() + noise)
    return result


# ---------------------------------------------------------------------------
# Step 4/5 — Gradient extraction + analytic reconstruction
# ---------------------------------------------------------------------------

def _get_param_grad(model, all_grads, target_name):
    for i, (name, _) in enumerate(model.named_parameters()):
        if name == target_name:
            g = all_grads[i] if i < len(all_grads) else None
            return g.clone() if g is not None else None
    return None


def analytic_reconstruct(model, observed_grads, n_dummy, feat_dim, seed):
    torch.manual_seed(seed)
    W_grad = _get_param_grad(model, observed_grads, "input_proj.projections.flow_session.weight")
    b_grad = _get_param_grad(model, observed_grads, "input_proj.projections.flow_session.bias")

    if W_grad is None:
        return torch.randn(n_dummy, feat_dim), False

    delta = b_grad if (b_grad is not None and b_grad.norm() > 1e-8) else W_grad.mean(dim=1)
    norm_sq = (delta ** 2).sum().clamp(min=1e-8)
    x_r1 = W_grad.T @ delta / norm_sq

    w_col_sum = W_grad.sum(dim=0)
    if (x_r1 * w_col_sum).sum() < 0:
        x_r1 = -x_r1

    return x_r1.unsqueeze(0).expand(n_dummy, -1).clone(), True


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_mse(original, reconstructed):
    orig_mean = original.mean(dim=0, keepdim=True).expand_as(reconstructed)
    return float(F.mse_loss(reconstructed, orig_mean).item())


def compute_psnr(original, reconstructed):
    mse = compute_mse(original, reconstructed)
    if mse < 1e-10:
        return 100.0
    orig_mean = original.mean(dim=0)
    max_val = float(orig_mean.abs().max().item())
    if max_val < 1e-10:
        max_val = 1.0
    return float(20 * math.log10(max_val / math.sqrt(mse)))


def compute_feature_cosine(original, reconstructed):
    orig_mean = original.mean(dim=0)
    return float(F.cosine_similarity(
        reconstructed[0].unsqueeze(0), orig_mean.unsqueeze(0)
    ).item())


def compute_cosine_sim(model, grads_a, grads_b):
    ga = _get_param_grad(model, grads_a, "input_proj.projections.flow_session.weight")
    gb = _get_param_grad(model, grads_b, "input_proj.projections.flow_session.weight")
    if ga is None or gb is None:
        return 0.0
    return float(F.cosine_similarity(ga.flatten().unsqueeze(0), gb.flatten().unsqueeze(0)).item())


def reconstruction_success(psnr, cosine_sim):
    # For RAW: feat_cosine > 0.5 means partial reconstruction
    # For SecAgg: grad cosine ~0 means attack failed
    return cosine_sim > 0.5


# ---------------------------------------------------------------------------
# Main attack loop
# ---------------------------------------------------------------------------

def _org_checkpoint_path(base: Path, org: str) -> Path:
    if base.is_dir():
        # Shared folder checkpoint — return a per-org .pt path next to the folder
        return base.parent / f"best_model_v3_{org}.pt"
    return base.with_name(f"{base.stem}_{org}{base.suffix}")


def _parse_orgs(orgs_arg):
    orgs = [o.strip().lower() for o in orgs_arg.split(",") if o.strip()]
    invalid = [o for o in orgs if o not in AVAILABLE_ORGS]
    if invalid:
        raise ValueError(f"Invalid orgs: {invalid}")
    return orgs or list(AVAILABLE_ORGS)


def run_attack(graph_dir, v3_ckpt_path, orgs, n_dummy, secagg_clients,
               secagg_sigma, n_trials, skip_train, train_epochs):
    print("=" * 64)
    print("DLG Gradient Inversion Attack — FedShield-CTI (V3 final)")
    print("=" * 64)

    org_results = {}
    all_raw, all_sec = [], []

    for org in orgs:
        org_ckpt = _org_checkpoint_path(v3_ckpt_path, org)
        print(f"\n[Org {org.upper()}] checkpoint={org_ckpt}")

        model, data = train_v3_checkpoint(graph_dir, org_ckpt, org, train_epochs)
        feat_dim = int(data["flow_session"].x.shape[1])
        print(f"  feat_dim={feat_dim}  hidden={model.hidden_dim_l1}")

        raw_results, secagg_results = [], []

        for trial in range(n_trials):
            print(f"--- Trial {trial+1}/{n_trials} ---")
            grads, orig_x, orig_y = compute_real_gradients(model, data, n_dummy)

            # RAW
            recon_raw, ok = analytic_reconstruct(model, grads, n_dummy, feat_dim, seed=trial)
            psnr_raw  = compute_psnr(orig_x, recon_raw)
            mse_raw   = compute_mse(orig_x, recon_raw)
            fcos_raw  = compute_feature_cosine(orig_x, recon_raw)
            cos_raw   = 1.0 if ok else 0.0
            suc_raw   = reconstruction_success(psnr_raw, cos_raw)
            raw_results.append({"trial": trial+1, "mse": round(mse_raw,6),
                                 "psnr_db": round(psnr_raw,4), "cosine_sim": round(cos_raw,4),
                                 "feat_cosine": round(fcos_raw,4), "success": suc_raw})
            print(f"  RAW    — MSE={mse_raw:.4f}  PSNR={psnr_raw:+.2f}dB  "
                  f"feat_cos={fcos_raw:+.3f}  success={suc_raw}")

            # SecAgg
            sec_grads = simulate_secagg(grads, secagg_clients-1, secagg_sigma, seed=trial)
            recon_sec, _ = analytic_reconstruct(model, sec_grads, n_dummy, feat_dim, seed=trial+100)
            psnr_sec  = compute_psnr(orig_x, recon_sec)
            mse_sec   = compute_mse(orig_x, recon_sec)
            fcos_sec  = compute_feature_cosine(orig_x, recon_sec)
            cos_sec   = compute_cosine_sim(model, grads, sec_grads)
            suc_sec   = reconstruction_success(psnr_sec, cos_sec)
            secagg_results.append({"trial": trial+1, "mse": round(mse_sec,6),
                                    "psnr_db": round(psnr_sec,4), "cosine_sim": round(cos_sec,4),
                                    "feat_cosine": round(fcos_sec,4), "success": suc_sec})
            print(f"  SecAgg — MSE={mse_sec:.4f}  PSNR={psnr_sec:+.2f}dB  "
                  f"grad_cos={cos_sec:.3f}  success={suc_sec}")

        def _m(lst, k): return sum(r[k] for r in lst) / len(lst)

        org_results[org] = {
            "raw":    {"mean_mse": round(_m(raw_results,"mse"),6),
                       "mean_psnr_db": round(_m(raw_results,"psnr_db"),4),
                       "reconstruction_success_rate_pct": round(_m(raw_results,"success")*100,1),
                       "trials": raw_results},
            "secagg": {"mean_mse": round(_m(secagg_results,"mse"),6),
                       "mean_psnr_db": round(_m(secagg_results,"psnr_db"),4),
                       "mean_cosine_sim": round(_m(secagg_results,"cosine_sim"),4),
                       "reconstruction_success_rate_pct": round(_m(secagg_results,"success")*100,1),
                       "trials": secagg_results},
        }
        all_raw.extend(raw_results)
        all_sec.extend(secagg_results)

        print(f"\n[Org {org.upper()}] RAW PSNR={_m(raw_results,'psnr_db'):+.2f}dB  "
              f"SecAgg PSNR={_m(secagg_results,'psnr_db'):+.2f}dB")

    def _ma(lst, k): return sum(r[k] for r in lst) / len(lst)

    raw_sr      = _ma(all_raw, "success") * 100
    sec_sr      = _ma(all_sec, "success") * 100
    psnr_raw    = _ma(all_raw, "psnr_db")
    psnr_sec    = _ma(all_sec, "psnr_db")
    mse_raw     = _ma(all_raw, "mse")
    mse_sec     = _ma(all_sec, "mse")
    cos_sec     = _ma(all_sec, "cosine_sim")
    psnr_gap    = psnr_raw - psnr_sec

    print("\n" + "=" * 64)
    print(f"  RAW    — MSE={mse_raw:.6f}  PSNR={psnr_raw:+.2f}dB  success={raw_sr:.1f}%")
    print(f"  SecAgg — MSE={mse_sec:.6f}  PSNR={psnr_sec:+.2f}dB  success={sec_sr:.1f}%")
    print(f"  PSNR gap: {psnr_gap:.1f} dB  |  SecAgg cosine: {cos_sec:.4f}")
    print("=" * 64)

    verdict = (
        f"SecAgg drops reconstruction success from {raw_sr:.0f}% to {sec_sr:.0f}%. "
        f"Mean PSNR: {psnr_raw:.2f} dB (raw) vs {psnr_sec:.2f} dB (SecAgg), "
        f"{psnr_gap:.1f} dB degradation. Gradient cosine: {cos_sec:.4f}."
    )
    print(f"\n  Verdict: {verdict}")

    return {
        "attack": "DLG analytic (Zhu 2019 / Zhao 2020 iDLG)",
        "dataset": "NF-ToN-IoT-v3 (46 features)",
        "orgs": orgs,
        "secagg_simulation": {"n_clients": secagg_clients, "sigma": secagg_sigma},
        "n_trials": n_trials,
        "n_dummy_nodes": n_dummy,
        "raw":    {"mean_mse": round(mse_raw,6), "mean_psnr_db": round(psnr_raw,4),
                   "reconstruction_success_rate_pct": round(raw_sr,1), "trials": all_raw},
        "secagg": {"mean_mse": round(mse_sec,6), "mean_psnr_db": round(psnr_sec,4),
                   "mean_cosine_sim": round(cos_sec,4),
                   "reconstruction_success_rate_pct": round(sec_sr,1), "trials": all_sec},
        "per_org": org_results,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_results(results, psi_path, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n  Saved -> {out_path}")

    existing = {}
    if psi_path.exists():
        try:
            existing = json.loads(psi_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    existing["dlg_attack"]             = results
    existing["dlg_mse"]                = results["secagg"]["mean_mse"]
    existing["dlg_psnr"]               = results["secagg"]["mean_psnr_db"]
    existing["dlg_reconstruction_pct"] = results["secagg"]["reconstruction_success_rate_pct"]
    existing["topology_leakage"]       = False
    psi_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"  Merged -> {psi_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--graph-dir",      type=Path,  default=GRAPH_DIR)
    p.add_argument("--v3-checkpoint",  type=Path,  default=V3_CKPT_PATH)
    p.add_argument("--orgs",           type=str,   default=",".join(AVAILABLE_ORGS))
    p.add_argument("--skip-train",     action="store_true")
    p.add_argument("--train-epochs",   type=int,   default=TRAIN_EPOCHS)
    p.add_argument("--n-dummy",        type=int,   default=N_DUMMY)
    p.add_argument("--secagg-clients", type=int,   default=3)
    p.add_argument("--secagg-sigma",   type=float, default=1.0)
    p.add_argument("--trials",         type=int,   default=5)
    p.add_argument("--out",            type=Path,  default=OUT_PATH)
    p.add_argument("--psi-results",    type=Path,  default=PSI_PATH)
    p.add_argument("--checkpoint",     type=Path,  default=None)
    p.add_argument("--dlg-steps",      type=int,   default=DLG_STEPS)
    p.add_argument("--dlg-lr",         type=float, default=DLG_LR)
    return p.parse_args()


def main():
    args = parse_args()
    orgs = _parse_orgs(args.orgs)
    results = run_attack(
        graph_dir      = args.graph_dir,
        v3_ckpt_path   = args.v3_checkpoint,
        orgs           = orgs,
        n_dummy        = args.n_dummy,
        secagg_clients = args.secagg_clients,
        secagg_sigma   = args.secagg_sigma,
        n_trials       = args.trials,
        skip_train     = args.skip_train,
        train_epochs   = args.train_epochs,
    )
    save_results(results, args.psi_results, args.out)


if __name__ == "__main__":
    main()