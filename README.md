# Aqua-PEWM: Physics-Aware Action-Conditioned World Model for Multi-Topology Aquaculture Simulation and a Preliminary Nile Tilapia IoT Probe

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Repository:** https://github.com/zqtigger/aqua_pewm

This reproducibility archive contains the complete PyTorch source code, mechanistic and cross-functional-form simulation environments, unit tests (including exact PyTorch autograd Jacobian verification and `normalize -> inverse` identity regression tests), raw Revision v5 benchmark JSON outputs with complete runtime configuration snapshots, and seed-42 trained checkpoints accompanying the manuscript:

> **Aqua-PEWM: A Physics-Aware Action-Conditioned World Model for Multi-Topology Aquaculture Simulation and a Preliminary Nile Tilapia IoT Probe**  
> Zhiyi Cheng, Shun Cheng\*, Junling Zhu  
> \*Corresponding author: `chengshun@zqu.edu.cn` (Co-authors: `chengzhiyi@gzasc.edu.cn`, `zhujunling@zqu.edu.cn`)

---

## 1. Repository Structure

```text
.
├── aqua_pewm/
│   ├── __init__.py
│   ├── baselines.py          # LSTM, GRU, GRU+CF, GRU+CF-Ens3, GRU+CF+Phys, TCN, Vanilla Transformer, PatchTST, Persistence, Diurnal-Climatology
│   ├── config.py             # Model, topology, and controller configuration dataclasses
│   ├── encoder.py            # Four-modality WaterStateEncoder
│   ├── eval_metrics.py       # Duration-weighted RMSE, NLL/CRPS/IS95/ECE, multi-scenario OOD AUROC/AUPRC + prevalence, held-out val_cal NH3 audit & split-conformal calibration, Moving-Block Bootstrap + Holm-Bonferroni
│   ├── losses.py             # Two-phase anti-collapse losses (boot-MSE, counterfactual response/anchor, FV mass-balance, conditioned monotonicity, isolated Phase-2 NLL)
│   ├── model.py              # AquaPEWM and decoupled 3-Head ZOH/OU ensemble
│   ├── mpc.py                # SafeAquaMPPI (41-dim low-rank knots + meal slots, AR(1) noise, ESS bisection, safety shield)
│   ├── physics_bias.py       # AquaticTransportAttentionBias and topology-aware prior matrices
│   ├── physics_eq.py         # Benson-Krause DO_sat, Emerson-EPA-Spotte NH3-N, exact full-chain Jacobian variance mapping, full-covariance Delta method
│   ├── real_data_adapter.py  # RealPondDatasetAdapter for aquaculture IoT CSV data
│   ├── simulator.py          # AquacultureDigitalTwin (Plant A), PerturbedAquaculturePlant (Plant B), IndependentAquaculturePlant (Plant C)
│   └── temporal_align.py     # MultiScaleAggregator and strict action-weather-state temporal alignment
├── tests/
│   └── test_aqua_pewm.py     # Unit tests: <1e-6 PyTorch autograd Jacobian + 1.7e-16 normalize->inverse identity tests
├── run_revision_v5.py        # End-to-end 3-seed Revision v5 benchmark runner (Parts A, B, C) with full config snapshots
├── eval_closed_loop.py       # 10-scenario 8-way fair storm closed-loop benchmark (Rule-IsoBudget, noSh, Oracle-MPC 72h K32, exact 2^10 permutation tests)
├── plot_revision_v5_figures.py # Generates publication figures fig2-fig9 from Revision v5 JSONs
├── benchmark_latency.py      # GPU & CPU SafeAquaMPPI.plan() latency benchmark
├── requirements.txt          # Pinned Python dependencies
└── results/revision_v5/
    ├── unified_single_pond.json  # Includes complete config_snapshot and 10-scenario closed-loop results
    ├── multitopo_3seed.json
    ├── real_tilapia_3seed.json   # Includes RMSE & CRPS/IS95 MBB Holm tests and full dataset provenance
    └── checkpoints_s42/          # Saved seed-42 checkpoints for independent inspection/evaluation
```

---

## 2. Environment Setup

Python 3.10+ with PyTorch 2.5.1 (CUDA 12.1 recommended; CPU supported):

```bash
git clone https://github.com/zqtigger/aqua_pewm.git
cd aqua_pewm
python -m venv .venv
# Activate virtual environment, then install pinned dependencies:
pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## 3. One-Command Reproduction Commands

### 3.1 Unit Tests & Exact Autograd Jacobian Verification (< 15 s)
Verifies physics equations, exact chain-rule Jacobian variance propagation against `torch.autograd.functional.jacobian` (`max abs error < 1e-6`), topology graphs, model forward/backward passes, and `SafeAquaMPPI`:

```bash
python tests/test_aqua_pewm.py
```

### 3.2 Full Revision v5 3-Seed Benchmark Suite (Parts A, B, C)
Reproduces all tables (`unified_single_pond.json`, `multitopo_3seed.json`, `real_tilapia_3seed.json`), serialized runtime `config_snapshot`, exact-inverse ground-truth evaluation, held-out `val_cal` $\mathrm{NH}_3$ covariance/conformal audits, multi-scenario OOD AUROC/AUPRC with prevalence, 10-scenario 8-way closed-loop control (`Rule-IsoBudget`, `Aqua-PEWM+MPPI(noSh)`, `Oracle-MPC(72h,K32)`), and Moving-Block Bootstrap tests on RMSE ($m=5, 15$) and DO CRPS/$\mathrm{IS}_{95}$ ($m=3, 6, 21$):

```bash
python run_revision_v5.py --parts A,B,C --out-dir results/revision_v5
```

> **Real-tank dataset prerequisite (Part C):** Clone `https://github.com/AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset` (commit `d95207b6f129c3de1f426ec90eed5a38f46832b8`, CC BY 4.0, DOI: `10.3390/s26134242`) into `data_public/tilapia_iot/` so `data_public/tilapia_iot/data/raw/live/raw_readings_new.csv` and `data_public/tilapia_iot/data/events/event_logs_new.csv` exist. Parts A and B run completely standalone without external downloads.

### 3.3 Regenerate All Manuscript Figures
```bash
python plot_revision_v5_figures.py
```

### 3.4 End-to-End GPU / CPU Decision Latency Benchmark
```bash
python benchmark_latency.py
```

---

## 4. License

The source code and accompanying model checkpoints in this repository are released under the [MIT License](LICENSE).

The external Nile tilapia IoT dataset is not bundled here and remains subject to its upstream **CC BY 4.0** license and citation requirements.
