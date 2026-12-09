# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU tests for Variance-Aware Sequence Policy Optimization (VA-SPO)."""

from contextlib import nullcontext
from functools import partial
import math
from types import SimpleNamespace
import unittest

import torch
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData, NonTensorStack
from torch.utils._python_dispatch import TorchDispatchMode

from verl.trainer.ppo.core_algos import (
    compute_policy_loss_gspo,
    compute_policy_loss_vaspo,
    get_policy_loss_fn,
)
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import left_right_2_no_padding
from verl.workers.config.actor import ActorConfig, PolicyLossConfig
from verl.workers.engine_workers import TrainingWorker
from verl.workers.utils.losses import compute_vaspo_group_ratio_stats, ppo_loss


def _actor_config(
    *,
    loss_mode: str = "vaspo",
    clip_ratio_low: float = 3e-4,
    clip_ratio_high: float = 4e-4,
    vaspo_alpha: float = 5.0,
    vaspo_beta: float = 5.0,
    vaspo_pos_denom_min: float = 0.05,
    loss_agg_mode: str = "seq-mean-token-mean",
) -> ActorConfig:
    return ActorConfig(
        strategy="fsdp",
        rollout_n=2,
        ppo_micro_batch_size_per_gpu=2,
        clip_ratio=clip_ratio_high,
        clip_ratio_low=clip_ratio_low,
        clip_ratio_high=clip_ratio_high,
        loss_agg_mode=loss_agg_mode,
        policy_loss=PolicyLossConfig(
            loss_mode=loss_mode,
            vaspo_alpha=vaspo_alpha,
            vaspo_beta=vaspo_beta,
            vaspo_pos_denom_min=vaspo_pos_denom_min,
        ),
    )


def _make_nested_batch(
    *,
    prompt_len: int,
    old_log_probs_list: list[torch.Tensor],
    new_log_probs_list: list[torch.Tensor],
    advantages_list: list[torch.Tensor],
    uids: list[str],
    response_masks_list: list[torch.Tensor] | None = None,
) -> tuple[TensorDict, dict[str, torch.Tensor]]:
    """Build a no-padding TensorDict and nested model_output matching verl's engine format."""
    bsz = len(old_log_probs_list)
    max_resp = max(t.numel() for t in old_log_probs_list)
    seq_len = prompt_len + max_resp

    prompts = torch.zeros(bsz, prompt_len, dtype=torch.long)
    responses = torch.zeros(bsz, max_resp, dtype=torch.long)
    input_ids = torch.zeros(bsz, seq_len, dtype=torch.long)
    attention_mask = torch.zeros(bsz, seq_len, dtype=torch.long)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(bsz, -1).clone()
    response_mask = torch.zeros(bsz, max_resp, dtype=torch.long)
    old_log_probs = torch.zeros(bsz, max_resp, dtype=torch.float32)
    advantages = torch.zeros(bsz, max_resp, dtype=torch.float32)

    full_lp_rows = []
    for i in range(bsz):
        rlen = old_log_probs_list[i].numel()
        attention_mask[i, : prompt_len + rlen] = 1
        if response_masks_list is None:
            response_mask[i, :rlen] = 1
        else:
            response_mask[i, :rlen] = response_masks_list[i]
        old_log_probs[i, :rlen] = old_log_probs_list[i]
        advantages[i, :rlen] = advantages_list[i]

        row = torch.zeros(prompt_len + rlen, dtype=torch.float32)
        row[prompt_len - 1 : prompt_len - 1 + rlen] = new_log_probs_list[i]
        full_lp_rows.append(row)

    data = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "response_mask": response_mask,
            "old_log_probs": old_log_probs,
            "advantages": advantages,
        },
        batch_size=[bsz],
    )
    data = left_right_2_no_padding(data)
    data["uid"] = NonTensorStack(*(NonTensorData(u) for u in uids))
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=None, global_batch_size=None)
    model_output = {"log_probs": torch.nested.as_nested_tensor(full_lp_rows, layout=torch.jagged)}
    return data, model_output


class TestVaspoOnCpu(unittest.TestCase):
    def test_vaspo_registered_and_recovers_gspo_when_static(self):
        self.assertIs(get_policy_loss_fn("vaspo"), compute_policy_loss_vaspo)

        old_log_prob = torch.tensor([[-1.0, -1.2, -0.8], [-0.5, -0.9, -1.1]])
        log_prob_vaspo = torch.tensor([[-0.9994, -1.1995, -0.8000], [-0.5005, -0.9005, -1.1000]], requires_grad=True)
        log_prob_gspo = log_prob_vaspo.detach().clone().requires_grad_(True)
        advantages = torch.tensor([[1.0, 1.0, 0.0], [-1.0, -1.0, 0.0]])
        response_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])

        cfg_gspo = _actor_config(loss_mode="gspo")
        loss_gspo, _ = compute_policy_loss_gspo(
            old_log_prob, log_prob_gspo, advantages, response_mask, "seq-mean-token-mean", cfg_gspo
        )
        loss_gspo.backward()

        # Case 1: sigma_r == 0 recovers GSPO exactly.
        cfg_vaspo = _actor_config(loss_mode="vaspo", vaspo_alpha=5.0, vaspo_beta=5.0)
        loss_zero_std, metrics_zero_std = compute_policy_loss_vaspo(
            old_log_prob,
            log_prob_vaspo,
            advantages,
            response_mask,
            "seq-mean-token-mean",
            cfg_vaspo,
            group_stds=torch.zeros(2),
            group_means=torch.ones(2),
        )
        loss_zero_std.backward()
        torch.testing.assert_close(loss_zero_std, loss_gspo)
        torch.testing.assert_close(log_prob_vaspo.grad, log_prob_gspo.grad)
        self.assertAlmostEqual(metrics_zero_std["actor/vaspo_group_std"], 0.0, places=6)
        self.assertAlmostEqual(metrics_zero_std["actor/vaspo_group_mean"], 1.0, places=6)

        # Case 2: alpha == beta == 0 recovers GSPO even with non-zero sigma_r.
        cfg_static = _actor_config(loss_mode="vaspo", vaspo_alpha=0.0, vaspo_beta=0.0)
        loss_static, _ = compute_policy_loss_vaspo(
            old_log_prob,
            log_prob_vaspo.detach().clone(),
            advantages,
            response_mask,
            "seq-mean-token-mean",
            cfg_static,
            group_stds=torch.tensor([0.05, 0.05]),
        )
        torch.testing.assert_close(loss_static, loss_gspo)

        # Case 3: group_stds is None falls back cleanly to static GSPO bounds.
        loss_none, _ = compute_policy_loss_vaspo(
            old_log_prob,
            log_prob_vaspo.detach().clone(),
            advantages,
            response_mask,
            "seq-mean-token-mean",
            cfg_vaspo,
            group_stds=None,
        )
        torch.testing.assert_close(loss_none, loss_gspo)

    def test_vaspo_matches_algorithm1_formula_and_gradient_flow(self):
        # Construct two trajectories in the same group with sigma_r = 0.05, alpha = beta = 5.0:
        #   eps_pos = 0.0004 / (1 - 5 * 0.05) = 0.0004 / 0.75 = 0.0005333...
        #   eps_neg = 0.0003 / (1 + 5 * 0.05) = 0.0003 / 1.25 = 0.00024
        # Trajectory 0 (A > 0): ratio = exp(0.00045) ≈ 1.0004501
        #   - exceeds static GSPO upper bound (1.0004), so GSPO clips it
        #   - stays inside expanded VA-SPO upper bound (1.0005333), so VA-SPO keeps it unclipped!
        # Trajectory 1 (A < 0): ratio = exp(-0.00027) ≈ 0.9997300
        #   - stays inside static GSPO lower bound (0.9997), so GSPO does NOT clip it
        #   - falls below compressed VA-SPO lower bound (0.99976), so VA-SPO clips it!
        old_log_prob = torch.zeros(2, 3)
        delta = torch.tensor([[0.00045, 0.00045, 0.0], [-0.00027, -0.00027, 0.0]])
        log_prob_vaspo = delta.clone().requires_grad_(True)
        log_prob_gspo = delta.clone().requires_grad_(True)
        advantages = torch.tensor([[2.0, 2.0, 0.0], [-2.0, -2.0, 0.0]])
        response_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
        group_stds = torch.tensor([0.05, 0.05])

        cfg_gspo = _actor_config(loss_mode="gspo", clip_ratio_low=3e-4, clip_ratio_high=4e-4)
        loss_gspo, metrics_gspo = compute_policy_loss_gspo(
            old_log_prob, log_prob_gspo, advantages, response_mask, "seq-mean-token-mean", cfg_gspo
        )
        loss_gspo.backward()

        cfg_vaspo = _actor_config(
            loss_mode="vaspo", clip_ratio_low=3e-4, clip_ratio_high=4e-4, vaspo_alpha=5.0, vaspo_beta=5.0
        )
        loss_vaspo, metrics_vaspo = compute_policy_loss_vaspo(
            old_log_prob,
            log_prob_vaspo,
            advantages,
            response_mask,
            "seq-mean-token-mean",
            cfg_vaspo,
            group_stds=group_stds,
        )
        loss_vaspo.backward()

        # Verify expected Algorithm 1 loss value.
        r0 = math.exp(0.00045)
        eps_neg = 0.0003 / (1.0 + 5.0 * 0.05)
        # Traj 0 unclipped: -2.0 * r0; Traj 1 clipped to 1 - eps_neg: -(-2.0) * (1 - eps_neg)
        expected_loss = 0.5 * (-2.0 * r0 + 2.0 * (1.0 - eps_neg))
        self.assertAlmostEqual(loss_vaspo.item(), expected_loss, places=6)

        # Verify gradient behavior:
        # In GSPO: traj 0 is clipped (zero grad), traj 1 is unclipped (non-zero grad).
        self.assertEqual(log_prob_gspo.grad[0].abs().sum().item(), 0.0)
        self.assertGreater(log_prob_gspo.grad[1, :2].abs().sum().item(), 0.0)
        # In VA-SPO: traj 0 is unclipped (non-zero grad), traj 1 is clipped (zero grad).
        self.assertGreater(log_prob_vaspo.grad[0, :2].abs().sum().item(), 0.0)
        self.assertEqual(log_prob_vaspo.grad[1].abs().sum().item(), 0.0)
        # Padding token has zero grad.
        self.assertEqual(log_prob_vaspo.grad[0, 2].item(), 0.0)

        # Verify clipfrac metrics.
        self.assertAlmostEqual(metrics_vaspo["actor/pg_clipfrac_upper"], 0.0, places=6)
        self.assertAlmostEqual(metrics_vaspo["actor/pg_clipfrac_lower"], 0.5, places=6)
        self.assertAlmostEqual(metrics_vaspo["actor/pg_clipfrac"], 0.5, places=6)
        self.assertAlmostEqual(metrics_gspo["actor/pg_clipfrac"], 0.5, places=6)

    def test_vaspo_ablation_modes_pos_only_and_neg_only(self):
        old_log_prob = torch.zeros(2, 2)
        log_prob = torch.tensor([[0.00045, 0.00045], [-0.00027, -0.00027]])
        advantages = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
        response_mask = torch.ones(2, 2)
        group_stds = torch.tensor([0.05, 0.05])

        # Positive dynamic only: neither trajectory is clipped.
        cfg_pos = _actor_config(vaspo_alpha=5.0, vaspo_beta=0.0)
        _, metrics_pos = compute_policy_loss_vaspo(
            old_log_prob, log_prob, advantages, response_mask, "seq-mean-token-mean", cfg_pos, group_stds=group_stds
        )
        self.assertAlmostEqual(metrics_pos["actor/pg_clipfrac_upper"], 0.0, places=6)
        self.assertAlmostEqual(metrics_pos["actor/pg_clipfrac_lower"], 0.0, places=6)

        # Negative dynamic only: both trajectories are clipped (upper by static 1.0004, lower by compressed 0.99976).
        cfg_neg = _actor_config(vaspo_alpha=0.0, vaspo_beta=5.0)
        _, metrics_neg = compute_policy_loss_vaspo(
            old_log_prob, log_prob, advantages, response_mask, "seq-mean-token-mean", cfg_neg, group_stds=group_stds
        )
        self.assertAlmostEqual(metrics_neg["actor/pg_clipfrac_upper"], 0.5, places=6)
        self.assertAlmostEqual(metrics_neg["actor/pg_clipfrac_lower"], 0.5, places=6)

    def test_vaspo_pole_guard_prevents_nan_and_sign_inversion(self):
        old_log_prob = torch.zeros(2, 2)
        log_prob = torch.tensor([[0.005, 0.005], [-0.005, -0.005]], requires_grad=True)
        advantages = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
        response_mask = torch.ones(2, 2)
        # alpha * sigma_r = 5.0 * 0.5 = 2.5 > 1.0 (past the pole at sigma_r = 1/alpha = 0.2)
        group_stds = torch.tensor([0.5, 0.5])

        cfg = _actor_config(
            clip_ratio_low=3e-4, clip_ratio_high=4e-4, vaspo_alpha=5.0, vaspo_beta=5.0, vaspo_pos_denom_min=0.05
        )
        loss, metrics = compute_policy_loss_vaspo(
            old_log_prob, log_prob, advantages, response_mask, "seq-mean-token-mean", cfg, group_stds=group_stds
        )
        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(log_prob.grad).all().item())
        # Max expanded upper bound = 4e-4 / 0.05 = 0.008; exp(0.005) ≈ 1.00501 < 1.008 -> unclipped.
        self.assertAlmostEqual(metrics["actor/pg_clipfrac_upper"], 0.0, places=6)
        self.assertAlmostEqual(metrics["actor/pg_clipfrac_lower"], 0.5, places=6)

    def test_vaspo_config_validation(self):
        with self.assertRaisesRegex(ValueError, "vaspo_alpha"):
            PolicyLossConfig(loss_mode="vaspo", vaspo_alpha=-1.0)
        with self.assertRaisesRegex(ValueError, "vaspo_beta"):
            PolicyLossConfig(loss_mode="vaspo", vaspo_beta=-0.1)
        with self.assertRaisesRegex(ValueError, "vaspo_pos_denom_min"):
            PolicyLossConfig(loss_mode="vaspo", vaspo_pos_denom_min=0.0)
        with self.assertRaisesRegex(ValueError, "vaspo_pos_denom_min"):
            PolicyLossConfig(loss_mode="vaspo", vaspo_pos_denom_min=1.5)

    def test_compute_vaspo_group_ratio_stats_nested_and_padded(self):
        # Group "g1": 2 samples with small opposite shifts near 1.0 (tests shifted float64 precision)
        # Group "g2": 1 sample (singleton -> std must be 0.0)
        old_lps = [
            torch.tensor([-1.0, -1.0, -1.0]),
            torch.tensor([-2.0, -2.0]),
            torch.tensor([-0.5, -0.5, -0.5, -0.5]),
        ]
        new_lps = [
            torch.tensor([-1.0 + 1e-4, -1.0 + 1e-4, -99.0]),  # last token masked out
            torch.tensor([-2.0 - 1e-4, -2.0 - 1e-4]),
            torch.tensor([-0.5 + 2e-3, -0.5 + 2e-3, -0.5 + 2e-3, -0.5 + 2e-3]),
        ]
        masks = [
            torch.tensor([1, 1, 0], dtype=torch.long),
            torch.tensor([1, 1], dtype=torch.long),
            torch.tensor([1, 1, 1, 1], dtype=torch.long),
        ]
        advs = [torch.ones(3), -torch.ones(2), torch.ones(4)]
        uids = ["g1", "g1", "g2"]

        data, model_output = _make_nested_batch(
            prompt_len=3,
            old_log_probs_list=old_lps,
            new_log_probs_list=new_lps,
            advantages_list=advs,
            uids=uids,
            response_masks_list=masks,
        )

        # Mixed format: nested full-sequence log_probs with padded response_mask/old_log_probs
        # (produced by left_right_2_no_padding)
        means_mixed, stds_mixed = compute_vaspo_group_ratio_stats(
            log_probs=model_output["log_probs"],
            old_log_probs=data["old_log_probs"],
            response_mask=data["response_mask"],
            uids=uids,
            data=data,
        )

        # Fully nested format (TransferQueue v1 format where response_mask and old_log_probs are nested)
        nested_olp = torch.nested.as_nested_tensor(old_lps, layout=torch.jagged)
        nested_rm = torch.nested.as_nested_tensor(masks, layout=torch.jagged)
        means_nested, stds_nested = compute_vaspo_group_ratio_stats(
            log_probs=model_output["log_probs"],
            old_log_probs=nested_olp,
            response_mask=nested_rm,
            uids=uids,
        )

        # Padded format must agree identically
        padded = data.select("old_log_probs", "response_mask").to_padded_tensor()
        padded_new_lp = torch.zeros_like(padded["old_log_probs"])
        for i, row in enumerate(new_lps):
            padded_new_lp[i, : row.numel()] = row
        means_padded, stds_padded = compute_vaspo_group_ratio_stats(
            log_probs=padded_new_lp,
            old_log_probs=padded["old_log_probs"],
            response_mask=padded["response_mask"],
            uids=uids,
        )

        r0, r1, r2 = math.exp(1e-4), math.exp(-1e-4), math.exp(2e-3)
        expected_mean_g1 = 0.5 * (r0 + r1)
        expected_std_g1 = 0.5 * abs(r0 - r1)
        expected_means = torch.tensor([expected_mean_g1, expected_mean_g1, r2], dtype=torch.float32)
        expected_stds = torch.tensor([expected_std_g1, expected_std_g1, 0.0], dtype=torch.float32)

        torch.testing.assert_close(means_nested, expected_means, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(stds_nested, expected_stds, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(means_mixed, means_nested)
        torch.testing.assert_close(stds_mixed, stds_nested)
        torch.testing.assert_close(means_padded, means_nested)
        torch.testing.assert_close(stds_padded, stds_nested)

        # Empty batch
        empty_means, empty_stds = compute_vaspo_group_ratio_stats(
            log_probs=torch.empty(0, 2),
            old_log_probs=torch.empty(0, 2),
            response_mask=torch.empty(0, 2),
            uids=[],
        )
        self.assertEqual(empty_means.numel(), 0)
        self.assertEqual(empty_stds.numel(), 0)

    def test_ppo_loss_vaspo_end_to_end_and_no_dynamic_boolean_indexing(self):
        class _BooleanIndexDetector(TorchDispatchMode):
            def __init__(self):
                self.dynamic_ops = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is torch.ops.aten.index.Tensor:
                    indices = args[1] if len(args) > 1 else ()
                    if any(isinstance(idx, torch.Tensor) and idx.dtype == torch.bool for idx in indices):
                        self.dynamic_ops.append((func, tuple(idx.shape for idx in indices if idx is not None)))
                elif func is torch.ops.aten.nonzero.default:
                    self.dynamic_ops.append((func, tuple(args[0].shape)))
                return func(*args, **(kwargs or {}))

        data, model_output = _make_nested_batch(
            prompt_len=2,
            old_log_probs_list=[torch.zeros(2), torch.zeros(3)],
            new_log_probs_list=[torch.tensor([0.00045, 0.00045]), torch.tensor([-0.00027, -0.00027, -0.00027])],
            advantages_list=[torch.tensor([2.0, 2.0]), torch.tensor([-2.0, -2.0, -2.0])],
            uids=["p1", "p1"],
        )
        data["vaspo_group_stds"] = torch.tensor([0.05, 0.05])
        data["vaspo_group_means"] = torch.tensor([1.00009, 1.00009])

        cfg = _actor_config(loss_mode="vaspo", vaspo_alpha=5.0, vaspo_beta=5.0)
        with _BooleanIndexDetector() as detector:
            loss, metrics = ppo_loss(cfg, model_output, data)

        self.assertEqual(detector.dynamic_ops, [])
        self.assertIn("actor/vaspo_group_std", metrics)
        self.assertIn("actor/vaspo_group_mean", metrics)
        self.assertIn("actor/pg_clipfrac_upper", metrics)
        self.assertIn("actor/pg_clipfrac_lower", metrics)
        self.assertAlmostEqual(metrics["actor/pg_clipfrac_upper"].aggregate(), 0.0, places=6)
        # 3 clipped tokens in traj 1 out of 2 + 3 = 5 total valid tokens
        self.assertAlmostEqual(metrics["actor/pg_clipfrac_lower"].aggregate(), 0.6, places=6)
        self.assertTrue(torch.isfinite(loss).item())

    def test_training_worker_two_pass_vaspo_populates_and_cleans_stats(self):
        cfg = _actor_config(loss_mode="vaspo", vaspo_alpha=5.0, vaspo_beta=5.0)
        data, model_output = _make_nested_batch(
            prompt_len=2,
            old_log_probs_list=[torch.zeros(2), torch.zeros(2)],
            new_log_probs_list=[torch.tensor([0.00045, 0.00045]), torch.tensor([-0.00027, -0.00027])],
            advantages_list=[torch.tensor([2.0, 2.0]), torch.tensor([-2.0, -2.0])],
            uids=["p1", "p1"],
        )
        tu.assign_non_tensor(data, calculate_entropy=True, global_token_num=NonTensorData([4, 4]))

        captured: dict[str, object] = {}

        class _FakeEngine:
            def train_mode(self, **kwargs):
                return nullcontext()

            def get_data_parallel_group(self):
                return None

            def is_mp_src_rank_with_outputs(self):
                return False

            def infer_batch(self, stats_data, loss_function=None):
                captured["pass1_loss_fn"] = loss_function
                captured["pass1_calc_entropy"] = tu.get(stats_data, "calculate_entropy")
                return {"model_output": model_output}

            def train_batch(self, train_data, loss_function):
                captured["pass2_calc_entropy"] = tu.get(train_data, "calculate_entropy")
                captured["pass2_stds"] = train_data["vaspo_group_stds"].clone()
                captured["pass2_means"] = train_data["vaspo_group_means"].clone()
                loss, metrics = loss_function(model_output=model_output, data=train_data, dp_group=None)
                return {"loss": [loss.detach().item()], "metrics": metrics, "model_output": {}}

        worker = object.__new__(TrainingWorker)
        worker.engine = _FakeEngine()
        worker.engine_config = SimpleNamespace(
            forward_only=False,
            use_dynamic_bsz=False,
            max_token_len_per_gpu=1024,
            micro_batch_size_per_gpu=2,
            use_fused_kernels=False,
            dynamic_context_parallel=False,
        )
        worker.model_config = {"use_remove_padding": True}
        worker.flops_counter = None
        worker.device_name = "cpu"
        worker.loss_fn = partial(ppo_loss, config=cfg)

        self.assertTrue(worker._is_vaspo_enabled())
        worker.train_batch(data)

        # Pass 1 ran no-grad stats with loss_function=None and calculate_entropy=False,
        # without mutating calculate_entropy for Pass 2.
        self.assertIsNone(captured["pass1_loss_fn"])
        self.assertFalse(captured["pass1_calc_entropy"])
        self.assertTrue(captured["pass2_calc_entropy"])

        r0, r1 = math.exp(0.00045), math.exp(-0.00027)
        expected_std = 0.5 * abs(r0 - r1)
        expected_mean = 0.5 * (r0 + r1)
        torch.testing.assert_close(captured["pass2_stds"], torch.tensor([expected_std, expected_std]))
        torch.testing.assert_close(captured["pass2_means"], torch.tensor([expected_mean, expected_mean]))

        # Temporary VA-SPO tensors are cleaned up from caller's TensorDict after train_batch.
        self.assertNotIn("vaspo_group_stds", data.keys())
        self.assertNotIn("vaspo_group_means", data.keys())

    def test_training_worker_non_output_pp_stage_and_missing_uid(self):
        cfg = _actor_config(loss_mode="vaspo")
        data, _ = _make_nested_batch(
            prompt_len=2,
            old_log_probs_list=[torch.zeros(2), torch.zeros(2)],
            new_log_probs_list=[torch.zeros(2), torch.zeros(2)],
            advantages_list=[torch.ones(2), -torch.ones(2)],
            uids=["p1", "p1"],
        )

        class _NonOutputStageEngine:
            def get_data_parallel_group(self):
                return None

            def infer_batch(self, stats_data, loss_function=None):
                return {}

        worker = object.__new__(TrainingWorker)
        worker.engine = _NonOutputStageEngine()
        worker.engine_config = SimpleNamespace(dynamic_context_parallel=False)
        worker.loss_fn = partial(ppo_loss, config=cfg)

        worker._populate_vaspo_group_stats(data)
        torch.testing.assert_close(data["vaspo_group_stds"], torch.zeros(2))
        torch.testing.assert_close(data["vaspo_group_means"], torch.ones(2))

        # Missing uid raises a descriptive ValueError.
        data.pop("uid")
        with self.assertRaisesRegex(ValueError, "uid"):
            worker._populate_vaspo_group_stats(data)


if __name__ == "__main__":
    unittest.main()
