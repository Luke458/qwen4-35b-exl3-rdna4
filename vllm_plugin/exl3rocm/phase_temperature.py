"""Phase-aware sampling: a separate temperature inside the model's reasoning (<think> ... </think>).

EXL3_THINK_TEMPERATURE=<t> sets the server default (unset or 0: off); a request overrides it with
`"vllm_xargs": {"think_temperature": t}` (0 turns it off for that request). Tokens sampled inside the
reasoning section use temperature t; the answer keeps the request's own temperature (the server
default comes from `--override-generation-config`). Greedy requests (temperature 0) are left alone.

Model Runner V2's thinking-token budget already tracks, on the GPU and without a host sync, each
request's last reasoning start / end marker and extends it over the step's draft tokens, so a row is
known to be inside the reasoning section at the exact token, also within one MTP verify step that
crosses </think>. This module reuses that state: a request with a think temperature but no thinking
budget gets an unreachable budget (INT32_MAX) so the marker cache is kept, and after the budget step
one kernel multiplies the logits of every in-reasoning row by T_request / t. The sampler then divides
by T_request (or skips the division at 1.0), so plain sampling, top-k / top-p and the rejection
sampler, which takes these processed target logits, all see temperature t inside <think>.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import torch

logger = logging.getLogger("vllm.exl3rocm")

ENV = "EXL3_THINK_TEMPERATURE"
XARG = "think_temperature"
_SAMPLING_EPS = 1e-5  # vllm.sampling_params: below this a request is greedy
_INT32_MAX = np.iinfo(np.int32).max
_BLOCK = 8192
_KERNEL = None


def think_temperature(sampling_params) -> float:
    """The request's reasoning temperature, 0.0 when phase-aware sampling does not apply."""
    if sampling_params.temperature < _SAMPLING_EPS:
        return 0.0
    extra = sampling_params.extra_args or {}
    t = extra.get(XARG)
    if t is None:
        t = os.environ.get(ENV, "") or 0.0
    t = float(t)
    return t if t >= _SAMPLING_EPS else 0.0


def logit_scale(sampling_params) -> float:
    """Factor for in-reasoning logits so that the sampler's division by T_request yields 1 / t."""
    t = think_temperature(sampling_params)
    return float(sampling_params.temperature) / t if t else 1.0


def _kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    global _load_effective_token  # a module global, where Triton resolves called JIT functions
    from vllm.triton_utils import tl, triton
    from vllm.v1.worker.gpu.sample.thinking_budget import _load_effective_token

    @triton.jit
    def _phase_scale_kernel(
        logits_ptr,
        logits_stride,
        vocab_size,
        expanded_idx_mapping_ptr,
        scale_ptr,
        all_token_ids_ptr,
        all_token_ids_stride,
        total_len_ptr,
        input_ids_ptr,
        expanded_local_pos_ptr,
        cached_last_start_ptr,
        cached_last_end_ptr,
        start_ids_ptr,
        end_ids_ptr,
        START_LEN: tl.constexpr,
        END_LEN: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # Same marker scan as vLLM's _thinking_budget_kernel: committed markers come from the cache,
        # the step's draft prefix (input_ids at local positions >= 1) is scanned here.
        token_idx = tl.program_id(0).to(tl.int64)
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
        scale = tl.load(scale_ptr + req_state_idx)
        if scale == 1.0:
            return
        local_pos = tl.load(expanded_local_pos_ptr + token_idx)
        cur_req_first_pos = token_idx - local_pos
        total_len = tl.load(total_len_ptr + req_state_idx)
        effective_len = total_len + local_pos
        last_start = tl.load(cached_last_start_ptr + req_state_idx)
        last_end = tl.load(cached_last_end_ptr + req_state_idx)

        start_lo = total_len - START_LEN + 1
        if start_lo < 0:
            start_lo = 0
        for i in tl.range(start_lo, effective_len - START_LEN + 1):
            match = True
            for j in tl.static_range(0, START_LEN):
                actual = _load_effective_token(all_token_ids_ptr, all_token_ids_stride, input_ids_ptr,
                                               cur_req_first_pos, req_state_idx, total_len, i + j)
                match = match & (actual == tl.load(start_ids_ptr + j))
            if match:
                last_start = i
        end_lo = total_len - END_LEN + 1
        if end_lo < 0:
            end_lo = 0
        for i in tl.range(end_lo, effective_len - END_LEN + 1):
            match = True
            for j in tl.static_range(0, END_LEN):
                actual = _load_effective_token(all_token_ids_ptr, all_token_ids_stride, input_ids_ptr,
                                               cur_req_first_pos, req_state_idx, total_len, i + j)
                match = match & (actual == tl.load(end_ids_ptr + j))
            if match:
                last_end = i
        if last_start < 0 or last_start <= last_end:
            return

        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < vocab_size
        row = logits_ptr + token_idx * logits_stride
        tl.store(row + offs, tl.load(row + offs, mask=mask) * scale, mask=mask)

    _KERNEL = _phase_scale_kernel
    return _KERNEL


def apply_phase_scale(logits, expanded_idx_mapping, scale, all_token_ids, total_len, input_ids,
                      expanded_local_pos, cached_last_start, cached_last_end, start_ids, end_ids) -> None:
    """Multiply, in place, the fp32 logits of rows inside the reasoning section by scale[request]."""
    from vllm.triton_utils import triton

    num_tokens, vocab = logits.shape
    _kernel()[(num_tokens, triton.cdiv(vocab, _BLOCK))](
        logits, logits.stride(0), vocab, expanded_idx_mapping, scale,
        all_token_ids, all_token_ids.stride(0), total_len, input_ids, expanded_local_pos,
        cached_last_start, cached_last_end, start_ids, end_ids,
        START_LEN=start_ids.shape[0], END_LEN=end_ids.shape[0], BLOCK=_BLOCK,
    )


def track_request(state, req_idx: int, sampling_params, scale_np: np.ndarray, phase_np: np.ndarray) -> bool:
    """Host bookkeeping after ThinkingBudgetState.add_request: True when the request scales its
    reasoning logits (the scale buffer then needs a copy to the GPU)."""
    scale = logit_scale(sampling_params)
    phase = scale != 1.0
    phase_np[req_idx] = phase
    scale_np[req_idx] = scale
    if phase and not state.use_thinking_budget[req_idx]:
        # keep the marker cache for this request; the budget itself is never reached
        state.use_thinking_budget[req_idx] = True
        state.thinking_token_budget.np[req_idx] = _INT32_MAX
        state._budget_dirty = True
        state._reset_reqs.append(req_idx)
    return phase


def install() -> None:
    from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
    from vllm.v1.worker.gpu.sample.thinking_budget import ThinkingBudgetState as cls

    if getattr(cls, "_exl3_phase_temperature", False):
        return
    cls._exl3_phase_temperature = True
    orig_init, orig_add, orig_staged, orig_apply = (cls.__init__, cls.add_request,
                                                    cls.apply_staged_writes, cls.apply)

    def __init__(self, req_states, reasoning_config):
        orig_init(self, req_states, reasoning_config)
        if not self.enabled:
            if os.environ.get(ENV):
                logger.warning("exl3rocm: %s is set but the server has no reasoning markers "
                               "(--reasoning-parser); think temperature is off", ENV)
            return
        self._exl3_scale = UvaBackedTensor(self.max_num_reqs, dtype=torch.float32)
        self._exl3_scale.np.fill(1.0)
        self._exl3_scale.copy_to_uva()
        self._exl3_phase = np.zeros(self.max_num_reqs, dtype=bool)
        self._exl3_scale_dirty = False
        logger.info("exl3rocm: phase-aware sampling ready (server think temperature %s; reasoning "
                    "start %s, end %s)", os.environ.get(ENV) or "off",
                    self.reasoning_start_token_ids.tolist(), self.natural_reasoning_end_token_ids.tolist())

    def add_request(self, req_idx, sampling_params):
        may_mask = orig_add(self, req_idx, sampling_params)
        if not self.enabled:
            return may_mask
        old = float(self._exl3_scale.np[req_idx])
        phase = track_request(self, req_idx, sampling_params, self._exl3_scale.np, self._exl3_phase)
        self._exl3_scale_dirty |= float(self._exl3_scale.np[req_idx]) != old
        return may_mask or phase

    def apply_staged_writes(self):
        orig_staged(self)
        if self.enabled and self._exl3_scale_dirty:
            self._exl3_scale.copy_to_uva()
            self._exl3_scale_dirty = False

    def apply(self, logits, ctx):
        orig_apply(self, logits, ctx)
        if not self.enabled or not np.any(self._exl3_phase[ctx.idx_mapping_np]):
            return
        apply_phase_scale(logits, ctx.expanded_idx_mapping, self._exl3_scale.gpu,
                          self.req_states.all_token_ids.gpu, self.req_states.total_len.gpu,
                          ctx.input_ids, ctx.expanded_local_pos, self.cached_last_start,
                          self.cached_last_end, self.reasoning_start_token_ids,
                          self.natural_reasoning_end_token_ids)

    cls.__init__ = __init__
    cls.add_request = add_request
    cls.apply_staged_writes = apply_staged_writes
    cls.apply = apply
