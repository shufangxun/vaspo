# VA-SPO (Variance-Aware Sequence Policy Optimization)

VA-SPO is a sequence-level policy optimization algorithm built on top of GSPO (`seq-mean-token-mean`) that replaces static clipping bounds with variance-aware, asymmetric hyperbolic bounds driven by the within-group standard deviation $`\sigma_r`$ of sequence-level importance ratios:

- Upper bound expansion (positive advantages): $`\epsilon_{\text{pos}} = \frac{\epsilon_{\text{high}}}{\max(1 - \alpha \cdot \sigma_r,\ \text{vaspo\_pos\_denom\_min})}`$
- Lower bound compression (negative advantages): $`\epsilon_{\text{neg}} = \frac{\epsilon_{\text{low}}}{1 + \beta \cdot \sigma_r}`$

When $`\sigma_r \to 0`$ (or $`\alpha = \beta = 0`$), VA-SPO recovers static GSPO exactly.

Reference: [Variance-Aware Sequence Policy Optimization](https://arxiv.org/abs/2612.14253) (AAAI 2027).

## Canonical Scripts

| Script                      | Modality | Infer | Train | Platform |
|-----------------------------|----------|-------|-------|----------|
| `run_qwen3_vl_8b_fsdp.sh`   | Vision   | vLLM  | FSDP  | GPU/NPU  |
| `run_qwen3_8b_fsdp.sh`      | Text     | vLLM  | FSDP  | GPU/NPU  |

## Key Flags

- `actor_rollout_ref.actor.policy_loss.loss_mode=vaspo`
- `actor_rollout_ref.actor.policy_loss.vaspo_alpha=5.0` (recommended: `5.0` for VLMs, `1.0` for LLMs; `0.0` disables positive expansion)
- `actor_rollout_ref.actor.policy_loss.vaspo_beta=5.0` (recommended: `5.0` for VLMs, `1.0` for LLMs; `0.0` disables negative compression)
- `actor_rollout_ref.actor.policy_loss.vaspo_pos_denom_min=0.05` (pole guard for $`1 - \alpha \cdot \sigma_r`$)
- `actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean`
- `actor_rollout_ref.actor.clip_ratio_low=3e-4`
- `actor_rollout_ref.actor.clip_ratio_high=4e-4`
