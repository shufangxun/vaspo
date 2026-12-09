# Copyright 2025 Bytedance Ltd. and/or its affiliates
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


from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import torch
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import agg_loss, compute_value_loss, get_policy_loss_fn, kl_penalty
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.logger.metric import AggregationType, Metric
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import no_padding_2_padding
from verl.utils.tensor.torch_functional import masked_mean, masked_sum
from verl.workers.config import ActorConfig, CriticConfig


def sft_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]

    log_prob = model_output["log_probs"]

    if pad_mode == DatasetPadMode.NO_PADDING:
        # log_prob and loss mask are nested tensors of shape [bsz, j1]
        # for each sample, loss mask shape is [1, prompt_length + response_length]
        loss_mask = data["loss_mask"]

        log_prob_flatten = log_prob.values()
        loss_mask_flatten = loss_mask.values()

        # left-shift the loss mask by one token to align with log_prob
        loss_mask_flatten = torch.roll(loss_mask_flatten, shifts=-1, dims=0)

        # NOTE: loss is averaged over all tokens in the batch across all data parallel groups,
        # For FSDP backend, the loss is directly used for backward; while for Megatron backend,
        # the loss should be scaled by `num_microbatches` for pp schedule.
        loss = -masked_sum(log_prob_flatten, loss_mask_flatten) / batch_num_tokens * dp_size
    else:
        response_mask = data["response_mask"].to(bool)
        loss = -masked_sum(log_prob, response_mask) / batch_num_tokens * dp_size

    return loss, {}


def ppo_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    """Computes ppo loss from model output (log_prob, entropy, values, etc. ) and old_log_probs from data."""
    log_prob = no_padding_2_padding(model_output["log_probs"], data)
    entropy = model_output.get("entropy", None)
    if entropy is not None:
        entropy = no_padding_2_padding(entropy, data)
    sc_outputs = {
        key: no_padding_2_padding(model_output[key], data)
        for key in (
            "sc_correction",
            "sc_sampler_head_mass",
            "sc_train_head_mass",
            "sc_support_aligned",
            "sc_sampler_tail_mass",
            "sc_support_unknown",
        )
        if key in model_output
    }

    # global batch info for loss aggregation
    config.global_batch_info["dp_size"] = data["dp_size"]
    config.global_batch_info["batch_num_tokens"] = data["batch_num_tokens"]
    config.global_batch_info["global_batch_size"] = data["global_batch_size"]
    config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor

    # assumes that if any of the global batch info is set, the policy_loss_fn will
    # normalize using dp_size/global_bsz/global_token; in this case, metric aggregation should be SUM
    # to reflect the mean loss over the global batch
    if (
        data["dp_size"] > 1
        or data["batch_num_tokens"] is not None
        or data["global_batch_size"] is not None
        or config.loss_scale_factor is not None
    ):
        metric_aggregation = AggregationType.SUM
    else:
        metric_aggregation = AggregationType.MEAN

    metrics = {}

    # select fields and convert to padded tensor
    fields = ["response_mask", "old_log_probs", "advantages"]
    if "rollout_is_weights" in data:
        fields.append("rollout_is_weights")
    if "ref_log_prob" in data:
        fields.append("ref_log_prob")
    if "vaspo_group_stds" in data:
        fields.append("vaspo_group_stds")
    if "vaspo_group_means" in data:
        fields.append("vaspo_group_means")
    data = data.select(*fields).to_padded_tensor()

    response_mask = data["response_mask"].to(bool)
    # compute policy loss
    old_log_prob = data["old_log_probs"]
    advantages = data["advantages"]
    rollout_is_weights = data.get("rollout_is_weights", None)

    loss_agg_mode = config.loss_agg_mode

    loss_mode = config.policy_loss.get("loss_mode", "vanilla")

    policy_loss_fn = get_policy_loss_fn(loss_mode)
    policy_loss_kwargs = {"sc_correction": sc_outputs["sc_correction"]} if sc_outputs else {}
    if loss_mode == "vaspo":
        if "vaspo_group_stds" in data:
            policy_loss_kwargs["group_stds"] = data["vaspo_group_stds"]
        if "vaspo_group_means" in data:
            policy_loss_kwargs["group_means"] = data["vaspo_group_means"]
    pg_loss, pg_metrics = policy_loss_fn(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        config=config,
        rollout_is_weights=rollout_is_weights,
        **policy_loss_kwargs,
    )

    # AggregationType.MEAN for pg metrics: assumes policy_loss_fn normalizes by local_bsz/local_tokens
    # Ex: in compute_policy_loss_vanilla, pg_metrics are pg_clipfrac, ppo_kl, pg_clipfrac_lower
    pg_metrics = Metric.from_dict(pg_metrics, aggregation=AggregationType.MEAN)

    metrics.update(pg_metrics)
    metrics["actor/pg_loss"] = Metric(value=pg_loss, aggregation=metric_aggregation)
    # Response tokens whose update-forward log-prob is not bitwise equal to old_log_probs. The count is
    # summed across microbatches; it is scaled by dp_size so the worker's DP mean yields the global count.
    old_logprobs_mismatch = ((log_prob.float() != old_log_prob.float()) & response_mask).sum()
    metrics["actor/old_logprobs_mismatch_count"] = Metric(
        value=old_logprobs_mismatch * config.global_batch_info["dp_size"], aggregation=AggregationType.SUM
    )
    if sc_outputs:
        for key in (
            "sc_sampler_head_mass",
            "sc_train_head_mass",
            "sc_support_aligned",
            "sc_sampler_tail_mass",
            "sc_support_unknown",
        ):
            if key not in sc_outputs:
                continue
            if key in ("sc_support_aligned", "sc_sampler_tail_mass", "sc_support_unknown"):
                # Sum globally normalized token contributions across microbatches; the
                # worker's DP mean then yields a token-weighted fraction, even for uneven rows.
                global_tokens = config.global_batch_info["batch_num_tokens"]
                value = agg_loss(
                    sc_outputs[key],
                    response_mask,
                    "token-mean",
                    dp_size=config.global_batch_info["dp_size"],
                    batch_num_tokens=global_tokens,
                )
                aggregation = AggregationType.SUM if global_tokens is not None else AggregationType.MEAN
            else:
                value = masked_mean(sc_outputs[key], response_mask)
                aggregation = AggregationType.MEAN
            metrics[f"actor/{key}"] = Metric(value=value, aggregation=aggregation)
    policy_loss = pg_loss

    # add entropy loss
    if entropy is not None:
        entropy_loss = agg_loss(
            loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode, **config.global_batch_info
        )
        entropy_coeff = config.entropy_coeff
        policy_loss -= entropy_coeff * entropy_loss
        metrics["actor/entropy_loss"] = Metric(value=entropy_loss, aggregation=metric_aggregation)

    # add kl loss
    if config.use_kl_loss:
        ref_log_prob = data["ref_log_prob"]
        # compute kl loss
        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=config.kl_loss_type)
        kl_loss = agg_loss(
            loss_mat=kld, loss_mask=response_mask, loss_agg_mode=config.loss_agg_mode, **config.global_batch_info
        )

        policy_loss += kl_loss * config.kl_loss_coef
        metrics["kl_loss"] = Metric(value=kl_loss, aggregation=metric_aggregation)
        metrics["kl_coef"] = config.kl_loss_coef

    return policy_loss, metrics


def compute_vaspo_group_ratio_stats(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    uids: Sequence[Any],
    dp_group=None,
    data: TensorDict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute within-group mean and standard deviation of sequence-level policy ratios for VA-SPO.

    Implements Stage 1 of VA-SPO: computes the length-normalized sequence likelihood ratio
    ``s_{n,k}(theta) = exp((1 / |y_{n,k}|) * sum_t (log_prob - old_log_prob))`` for each trajectory,
    then aggregates the population mean and standard deviation per prompt group (``uid``) across the
    data-parallel group. Shifted float64 sufficient statistics (``d = s - 1``) avoid catastrophic
    cancellation when sequence ratios cluster closely around 1.0.

    Args:
        log_probs: Per-token log-probabilities from the current policy, either as a nested tensor of
            full sequences ``(bsz, prompt_len + response_len)``, a nested tensor of responses
            ``(bsz, response_len)``, or a padded tensor ``(bsz, response_len)``.
        old_log_probs: Per-token log-probabilities under the old policy, shape ``(bsz, response_len)``
            (nested or padded).
        response_mask: Binary/boolean mask over valid response tokens, shape ``(bsz, response_len)``
            (nested or padded).
        uids: Prompt group identifiers of length ``bsz``.
        dp_group: Optional ``torch.distributed`` process group across data-parallel ranks for
            synchronizing group statistics when trajectories of the same prompt span ranks.
        data: Optional batch ``TensorDict`` used by ``no_padding_2_padding`` when ``log_probs`` is
            nested while ``response_mask`` / ``old_log_probs`` are padded tensors.

    Returns:
        tuple[torch.Tensor, torch.Tensor]:
            - group_means: Float32 tensor of shape ``(bsz,)`` containing per-sample group mean.
            - group_stds: Float32 tensor of shape ``(bsz,)`` containing per-sample group std.
    """
    num_samples = len(uids)
    if num_samples == 0:
        scalar_ratios_list: list[float] = []
    elif log_probs.is_nested and response_mask.is_nested and old_log_probs.is_nested:
        lp_values = log_probs.values().detach().cpu().float()
        lp_offsets = log_probs.offsets().cpu().tolist()
        olp_values = old_log_probs.values().detach().cpu().float()
        olp_offsets = old_log_probs.offsets().cpu().tolist()
        rm_values = response_mask.values().detach().cpu().float()
        rm_offsets = response_mask.offsets().cpu().tolist()
        is_full_seq = any(
            (lp_offsets[i + 1] - lp_offsets[i]) > (rm_offsets[i + 1] - rm_offsets[i]) for i in range(num_samples)
        )
        scalar_ratios_list = []
        for i in range(num_samples):
            r_start, r_end = rm_offsets[i], rm_offsets[i + 1]
            resp_len = r_end - r_start
            if is_full_seq:
                seq_end = lp_offsets[i + 1]
                lp_i = lp_values[seq_end - resp_len - 1 : seq_end - 1]
            else:
                lp_i = lp_values[lp_offsets[i] : lp_offsets[i + 1]]
            olp_i = olp_values[olp_offsets[i] : olp_offsets[i + 1]]
            mask_i = rm_values[r_start:r_end]
            seq_len_i = mask_i.sum().clamp(min=1.0)
            neg_kl_seq_i = ((lp_i - olp_i) * mask_i).sum() / seq_len_i
            scalar_ratios_list.append(float(torch.exp(torch.clamp(neg_kl_seq_i, max=10.0)).item()))
    else:
        if log_probs.is_nested:
            assert data is not None, (
                "data TensorDict must be provided when log_probs is nested and response_mask/old_log_probs are padded"
            )
            lp = no_padding_2_padding(log_probs, data).detach().cpu().float()
        else:
            lp = log_probs.detach().cpu().float()
        olp = (old_log_probs.to_padded_tensor(0.0) if old_log_probs.is_nested else old_log_probs).detach().cpu().float()
        mask = (response_mask.to_padded_tensor(0) if response_mask.is_nested else response_mask).detach().cpu().float()
        seq_lengths = mask.sum(dim=-1).clamp(min=1.0)
        neg_kl_seq = ((lp - olp) * mask).sum(dim=-1) / seq_lengths
        scalar_ratios_list = torch.exp(torch.clamp(neg_kl_seq, max=10.0)).tolist()

    local_sum_d: dict[Any, float] = defaultdict(float)
    local_sum_d2: dict[Any, float] = defaultdict(float)
    local_count: dict[Any, int] = defaultdict(int)
    for uid, val in zip(uids, scalar_ratios_list, strict=True):
        d = float(val) - 1.0
        local_sum_d[uid] += d
        local_sum_d2[uid] += d * d
        local_count[uid] += 1

    if dp_group is not None and torch.distributed.is_initialized() and torch.distributed.get_world_size(dp_group) > 1:
        gathered_data: list[Any] = [None] * torch.distributed.get_world_size(dp_group)
        torch.distributed.all_gather_object(
            gathered_data, (dict(local_sum_d), dict(local_sum_d2), dict(local_count)), group=dp_group
        )
        global_sum_d: dict[Any, float] = defaultdict(float)
        global_sum_d2: dict[Any, float] = defaultdict(float)
        global_count: dict[Any, int] = defaultdict(int)
        for g_sum_d, g_sum_d2, g_cnt in gathered_data:
            for k, v in g_sum_d.items():
                global_sum_d[k] += v
                global_sum_d2[k] += g_sum_d2[k]
                global_count[k] += g_cnt[k]
    else:
        global_sum_d, global_sum_d2, global_count = local_sum_d, local_sum_d2, local_count

    global_id2mean: dict[Any, float] = {}
    global_id2std: dict[Any, float] = {}
    for uid, cnt in global_count.items():
        n = max(cnt, 1)
        mean_d = global_sum_d[uid] / n
        var = max((global_sum_d2[uid] / n) - (mean_d * mean_d), 0.0)
        global_id2mean[uid] = 1.0 + mean_d
        global_id2std[uid] = var**0.5

    group_means = torch.tensor([global_id2mean[uid] for uid in uids], dtype=torch.float32)
    group_stds = torch.tensor([global_id2std[uid] for uid in uids], dtype=torch.float32)
    return group_means, group_stds


def value_loss(config: CriticConfig, model_output, data: TensorDict, dp_group=None):
    """value loss

    Args:
        config: CriticConfig
        model_output: model output from the model
        data: the input to the model
        dp_group: data paralle group

    Returns:
        value loss
    """
    vpreds = no_padding_2_padding(model_output["values"], data)  # (bsz, response_length)

    # Normalize the value loss over the global mini-batch (dp_size / batch_num_tokens /
    # global_batch_size) instead of the local micro-batch, so the accumulated critic gradient is
    # invariant to how the mini-batch is split into micro-batches (as the actor's ppo_loss does).
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]
    global_batch_size = data["global_batch_size"]

    # When the loss is normalized over the global batch, each micro-batch contributes a partial sum,
    # so the loss metric must be aggregated with SUM to reflect the global-batch mean.
    if (
        dp_size > 1
        or batch_num_tokens is not None
        or global_batch_size is not None
        or config.loss_scale_factor is not None
    ):
        metric_aggregation = AggregationType.SUM
    else:
        metric_aggregation = AggregationType.MEAN

    # select fields and convert to padded tensor
    data = data.select("values", "returns", "response_mask").to_padded_tensor()
    values = data["values"]
    returns = data["returns"]
    response_mask = data["response_mask"].to(bool)

    vf_loss, vf_clipfrac = compute_value_loss(
        vpreds=vpreds,
        values=values,
        returns=returns,
        response_mask=response_mask,
        cliprange_value=config.cliprange_value,
        loss_agg_mode=config.loss_agg_mode,
        dp_size=dp_size,
        batch_num_tokens=batch_num_tokens,
        global_batch_size=global_batch_size,
        loss_scale_factor=config.loss_scale_factor,
    )

    metrics = {
        "critic/vf_loss": Metric(value=vf_loss, aggregation=metric_aggregation),
        "critic/vf_clipfrac": vf_clipfrac.detach().item(),
        "critic/vpred_mean": masked_mean(vpreds, response_mask).detach().item(),
    }

    return vf_loss, metrics
