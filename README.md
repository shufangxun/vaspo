# VA-SPO: Variance-Aware Sequence Policy Optimization

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-blue)](https://arxiv.org/abs/2612.14253)
[![arXiv](https://img.shields.io/badge/arXiv-2612.14253-b31b1b.svg)](https://arxiv.org/abs/2612.14253)
[![PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](https://arxiv.org/pdf/2612.14253)

Official implementation of **[Variance-Aware Sequence Policy Optimization (VA-SPO)](https://arxiv.org/abs/2612.14253)** (**AAAI 2027**), built on top of [`verl`](https://github.com/verl-project/verl).

## Introduction

Existing policy optimization algorithms such as GRPO, DAPO, and GSPO apply a single static clipping range across all prompts—a *Static Dilemma* that prematurely truncates valuable exploration on hard, heterogeneous prompts while failing to suppress noisy gradients from hallucinated rollouts. **VA-SPO** addresses this by measuring the within-group standard deviation $`\sigma_r`$ of length-normalized sequence likelihood ratios and dynamically reshaping the sequence-level trust region with asymmetric hyperbolic bounds: it expands the upper clipping bound ($`\epsilon_{\text{pos}} = \epsilon_{\text{high}} / (1 - \alpha \sigma_r)`$) for positive advantages to retain rare correct reasoning paths, and compresses the lower bound ($`\epsilon_{\text{neg}} = \epsilon_{\text{low}} / (1 + \beta \sigma_r)`$) for negative advantages to filter out optimization noise. As $`\sigma_r \to 0`$ (or $`\alpha = \beta = 0`$), VA-SPO recovers static GSPO exactly, while improving reasoning performance across both VLMs and text-only LLMs.

## Installation

Follow the standard `verl` environment setup (see [`README_verl.md`](README_verl.md) and [`docs/start/install.rst`](docs/start/install.rst) for Docker images and backend-specific wheels):

```bash
git clone https://github.com/shufangxun/vaspo.git
cd vaspo

# Option 1: uv (recommended)
uv sync --extra vllm --extra fsdp

# Option 2: editable install in an existing PyTorch / vLLM environment
pip install --no-deps -e .
```

## Quickstart

### 1. VLM Training (e.g., Qwen3-VL-8B)

```bash
MODEL_PATH=Qwen/Qwen3-VL-8B-Instruct \
TRAIN_FILE=$HOME/data/geo3k/train.parquet \
TEST_FILE=$HOME/data/geo3k/test.parquet \
bash examples/vaspo_trainer/run_qwen3_vl_8b_fsdp.sh
```

### 2. LLM Training (e.g., Qwen3-8B)

```bash
MODEL_PATH=Qwen/Qwen3-8B \
TRAIN_FILE=$HOME/data/dapo-math-17k/train.parquet \
TEST_FILE=$HOME/data/aime-2024/test.parquet \
bash examples/vaspo_trainer/run_qwen3_8b_fsdp.sh
```

> Set `VERL_USE_UV=0` if running directly in an existing conda/Docker Python environment instead of via `uv run`.

### 3. Enable VA-SPO in Any `verl` Training Script

VA-SPO works across `verl`'s training backends (FSDP, FSDP2, Megatron, TorchTitan, VeOmni, AutoModel). Add these flags to any GRPO/GSPO command:

```bash
actor_rollout_ref.actor.policy_loss.loss_mode=vaspo \
actor_rollout_ref.actor.policy_loss.vaspo_alpha=5.0 \
actor_rollout_ref.actor.policy_loss.vaspo_beta=5.0 \
actor_rollout_ref.actor.policy_loss.vaspo_pos_denom_min=0.05 \
actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
actor_rollout_ref.actor.clip_ratio_low=3e-4 \
actor_rollout_ref.actor.clip_ratio_high=4e-4
```

## Configuration

| Flag | Default | Description |
| :--- | :---: | :--- |
| `actor_rollout_ref.actor.policy_loss.loss_mode` | `"vanilla"` | Set to `"vaspo"` to enable VA-SPO. |
| `actor_rollout_ref.actor.policy_loss.vaspo_alpha` | `1.0` | Positive upper-bound sensitivity ($`\alpha \ge 0`$). Recommended: `5.0` for VLMs, `1.0` for LLMs; `0.0` keeps upper bound static. |
| `actor_rollout_ref.actor.policy_loss.vaspo_beta` | `1.0` | Negative lower-bound sensitivity ($`\beta \ge 0`$). Recommended: `5.0` for VLMs, `1.0` for LLMs; `0.0` keeps lower bound static. |
| `actor_rollout_ref.actor.policy_loss.vaspo_pos_denom_min` | `0.05` | Minimum clamp on $`(1 - \alpha \cdot \sigma_r)`$ in $`(0, 1]`$ for numerical stability. |
| `actor_rollout_ref.actor.clip_ratio_low` | `0.2` | Base lower clipping margin $`\epsilon_{\text{low}}`$ (recommended: `3e-4`). |
| `actor_rollout_ref.actor.clip_ratio_high` | `0.2` | Base upper clipping margin $`\epsilon_{\text{high}}`$ (recommended: `4e-4`). |
| `actor_rollout_ref.actor.loss_agg_mode` | `"token-mean"` | Recommended: `"seq-mean-token-mean"`. |

**Ablation toggles:**
- Static GSPO: `vaspo_alpha=0.0 vaspo_beta=0.0`
- Dynamic positive only: `vaspo_alpha=5.0 vaspo_beta=0.0`
- Dynamic negative only: `vaspo_alpha=0.0 vaspo_beta=5.0`

**Logged metrics:** `actor/vaspo_group_std`, `actor/vaspo_group_mean`, `actor/pg_clipfrac_upper`, `actor/pg_clipfrac_lower`, `actor/pg_clipfrac`, `actor/ppo_kl`.

## Code Structure

Core VA-SPO additions on top of `verl`:

- [`verl/trainer/ppo/core_algos.py`](verl/trainer/ppo/core_algos.py) — `compute_policy_loss_vaspo` (`loss_mode="vaspo"`)
- [`verl/workers/utils/losses.py`](verl/workers/utils/losses.py) — `compute_vaspo_group_ratio_stats` and `ppo_loss` integration
- [`verl/workers/engine_workers.py`](verl/workers/engine_workers.py) — two-pass group ratio dispersion pass in `TrainingWorker.train_batch`
- [`verl/workers/config/actor.py`](verl/workers/config/actor.py) & [`verl/trainer/config/actor/actor.yaml`](verl/trainer/config/actor/actor.yaml) — `PolicyLossConfig` parameters
- [`examples/vaspo_trainer/`](examples/vaspo_trainer/) — VLM and LLM launch scripts
- [`tests/trainer/ppo/test_vaspo_on_cpu.py`](tests/trainer/ppo/test_vaspo_on_cpu.py) — CPU unit tests

## Testing

```bash
pytest tests/trainer/ppo/test_vaspo_on_cpu.py
```

## Acknowledgements

Built upon [`verl`](https://github.com/verl-project/verl). The original `verl` README is kept at [`README_verl.md`](README_verl.md).
