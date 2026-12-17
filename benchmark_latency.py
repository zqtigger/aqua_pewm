# -*- coding: utf-8 -*-
"""Measure inference & SafeAquaMPPI planning latency and memory across topologies and devices."""
from __future__ import annotations

import csv
import json
import os
import platform
import time
from typing import Dict, List

import numpy as np
import torch

from aqua_pewm import AquaMPCConfig, AquaPEWM, AquaWorldModelConfig, SafeAquaMPPI
from train import _make_topology


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_fn(fn, device: torch.device, n_warmup: int = 5, n_runs: int = 25) -> tuple[float, float]:
    for _ in range(n_warmup):
        fn()
    _sync(device)
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times_ms)), float(np.std(times_ms, ddof=0))


def _make_dummy_inputs(cfg: AquaWorldModelConfig, batch: int, device: torch.device) -> dict:
    Lh, Lf, N = cfg.l_hist, cfg.l_fut, cfg.n_nodes
    return {
        "hist_wq": torch.randn(batch, Lh, N, cfg.wq_dim, device=device) * 0.2,
        "hist_wq_mask": torch.ones(batch, Lh, N, cfg.wq_mask_dim, device=device),
        "hist_bio": torch.rand(batch, Lh, N, cfg.bio_dim, device=device),
        "hist_env": torch.randn(batch, Lh, N, cfg.env_dim, device=device) * 0.2,
        "hist_act": torch.rand(batch, Lh, N, cfg.act_raw_dim, device=device),
        "fut_bio": torch.rand(batch, Lf, N, cfg.bio_dim, device=device),
        "fut_env": torch.randn(batch, Lf, N, cfg.env_dim, device=device) * 0.2,
        "fut_act": torch.rand(batch, Lf, N, cfg.act_raw_dim, device=device),
        "species_id": torch.zeros(batch, dtype=torch.long, device=device),
    }


@torch.no_grad()
def benchmark_one(
    topo_name: str,
    horizon_profile: str,
    device: torch.device,
    n_runs_fwd: int = 25,
    n_runs_mpc: int = 12,
) -> Dict:
    cfg = AquaWorldModelConfig(topology=_make_topology(topo_name), horizon_profile=horizon_profile)
    model = AquaPEWM(cfg).to(device).eval()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # 1. Single-sample 72h rollout (B=1)
    inp1 = _make_dummy_inputs(cfg, 1, device)
    fwd1_mean, fwd1_std = _time_fn(lambda: model(**inp1), device, n_warmup=5, n_runs=n_runs_fwd)

    # 2. Batched K=32 rollout
    inp32 = _make_dummy_inputs(cfg, 32, device)
    fwd32_mean, fwd32_std = _time_fn(lambda: model(**inp32), device, n_warmup=4, n_runs=max(10, n_runs_fwd // 2))

    # 3. Batched K=64 rollout
    inp64 = _make_dummy_inputs(cfg, 64, device)
    fwd64_mean, fwd64_std = _time_fn(lambda: model(**inp64), device, n_warmup=3, n_runs=max(8, n_runs_fwd // 3))

    # 4. End-to-end SafeAquaMPPI (K=32, n_iter=2)
    mpc32 = SafeAquaMPPI(model, AquaMPCConfig(K=32, n_iter=2), cfg)

    def _run_mpc32():
        mpc32.plan(
            inp1["hist_wq"], inp1["hist_wq_mask"], inp1["hist_bio"], inp1["hist_env"], inp1["hist_act"],
            inp1["fut_bio"], inp1["fut_env"], species_id=inp1["species_id"], current_hour_of_day=6.0,
        )

    mpc32_mean, mpc32_std = _time_fn(_run_mpc32, device, n_warmup=3, n_runs=n_runs_mpc)

    # 5. End-to-end SafeAquaMPPI (K=64, n_iter=3)
    mpc64 = SafeAquaMPPI(model, AquaMPCConfig(K=64, n_iter=3), cfg)

    def _run_mpc64():
        mpc64.plan(
            inp1["hist_wq"], inp1["hist_wq_mask"], inp1["hist_bio"], inp1["hist_env"], inp1["hist_act"],
            inp1["fut_bio"], inp1["fut_env"], species_id=inp1["species_id"], current_hour_of_day=6.0,
        )

    mpc64_mean, mpc64_std = _time_fn(_run_mpc64, device, n_warmup=2, n_runs=max(6, n_runs_mpc // 2))

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    row = {
        "topology": topo_name,
        "n_nodes": cfg.n_nodes,
        "horizon_profile": horizon_profile,
        "l_fut": cfg.l_fut,
        "seq_len": (cfg.l_hist + cfg.l_fut) * cfg.n_nodes,
        "device": device.type,
        "params": model.param_count(),
        "size_mb": round(model.size_mb(), 2),
        "fwd_b1_ms": fwd1_mean,
        "fwd_b1_std": fwd1_std,
        "fwd_b32_ms": fwd32_mean,
        "fwd_b32_std": fwd32_std,
        "fwd_b64_ms": fwd64_mean,
        "fwd_b64_std": fwd64_std,
        "mppi_k32_it2_ms": mpc32_mean,
        "mppi_k32_it2_std": mpc32_std,
        "mppi_k64_it3_ms": mpc64_mean,
        "mppi_k64_it3_std": mpc64_std,
        "rt_margin_k32": 600000.0 / max(mpc32_mean, 1e-6),
        "rt_margin_k64": 600000.0 / max(mpc64_mean, 1e-6),
        "peak_vram_mb": peak_vram_mb,
    }
    del model, inp1, inp32, inp64, mpc32, mpc64
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def main():
    out_dir = os.path.join("results", "latency_benchmark")
    os.makedirs(out_dir, exist_ok=True)

    devices = [torch.device("cpu")]
    gpu_name = "N/A"
    if torch.cuda.is_available():
        devices.insert(0, torch.device("cuda"))
        gpu_name = torch.cuda.get_device_name(0)

    specs = [
        ("single_pond_3layer", "full"),
        ("single_pond_3layer", "compact"),
        ("ras_4unit", "compact"),
        ("multi_pond_4x2", "compact"),
    ]

    rows: List[Dict] = []
    for dev in devices:
        n_fwd = 30 if dev.type == "cuda" else 10
        n_mpc = 15 if dev.type == "cuda" else 5
        for topo, prof in specs:
            r = benchmark_one(topo, prof, dev, n_runs_fwd=n_fwd, n_runs_mpc=n_mpc)
            rows.append(r)
            print(
                f"[{dev.type:4s} | {topo:18s} | {prof:7s} | S={r['seq_len']:3d}] "
                f"B=1: {r['fwd_b1_ms']:6.2f}±{r['fwd_b1_std']:4.2f} ms | "
                f"B=64: {r['fwd_b64_ms']:7.2f} ms | "
                f"MPPI(32x2): {r['mppi_k32_it2_ms']:7.2f} ms ({r['rt_margin_k32']:,.0f}x RT) | "
                f"MPPI(64x3): {r['mppi_k64_it3_ms']:8.2f} ms ({r['rt_margin_k64']:,.0f}x RT) | "
                f"VRAM: {r['peak_vram_mb']:.1f} MB",
                flush=True,
            )

    meta = {
        "cpu": platform.processor(),
        "cpu_threads": torch.get_num_threads(),
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "control_period_ms": 600000.0,
    }
    with open(os.path.join(out_dir, "latency_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=2)

    with open(os.path.join(out_dir, "latency_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nSaved latency benchmark to {out_dir}")


if __name__ == "__main__":
    main()
