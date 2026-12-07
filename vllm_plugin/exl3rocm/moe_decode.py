"""EXL3_MOE_DECODE=1 (default): the whole Qwen4 MoE block in a short fixed kernel sequence at decode.

vLLM's MoE runner, for one token, runs the shared expert (gate/up GEMV, silu_mul, down GEMV), then its 2048->1
gate GEMM, a sigmoid and a multiply, the router GEMM, the top-k kernel, the routed experts (moe_ops: slot
indices, gate/up GEMV, silu_mul, down GEMV, weighted sum) and the final add: ~22 kernels, ~100 us per layer on
the 9070 XT, most of it per-kernel latency rather than bytes. For blocks of at most `Exl3Experts.chunk_tokens`
tokens this forward runs instead:

    router GEMM -> shared gate/up GEMV -> silu_mul -> shared down GEMV
    -> route (softmax, top-k, renormalize, slot indices; Triton)
    -> routed gate/up GEMV -> silu_mul -> routed down GEMV
    -> combine (weighted sum + sigmoid(x . shared_gate) * shared; Triton)

Same math as the runner's path (fp32 softmax/top-k, ties to the lower expert index; the shared gate's dot and
sigmoid in fp32 instead of an fp16 GEMM output). Used only when the block matches what it reproduces: EXL3
routed experts, an unfused shared expert with a sigmoid gate, softmax top-k with renormalization, no routed
scaling, one GPU, no EPLB or sequence parallelism. Anything else, and larger batches (prefill), take vLLM's path.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger

logger = init_logger("vllm.exl3rocm")

ENV = "EXL3_MOE_DECODE"


def _eligible(block):
    """The block's Exl3Experts when the fast path reproduces this block's MoE, else None (reason logged once)."""
    runner = getattr(block, "experts", None)
    routed = getattr(runner, "routed_experts", None)
    ex = getattr(routed, "exl3_experts", None)
    reasons = []
    if ex is None:
        reasons.append("routed experts are not EXL3")
    se = getattr(block, "shared_expert", None)
    if se is None or getattr(se, "expert_gate", None) is None:
        reasons.append("no unfused shared expert with a gate")
    elif getattr(getattr(se.expert_gate, "weight", None), "shape", None) is None \
            or tuple(se.expert_gate.weight.shape) != (1, getattr(ex, "H", -1)):
        reasons.append("unexpected shared expert gate shape")
    router = getattr(runner, "router", None)
    if type(router).__name__ != "FusedTopKRouter" or getattr(router, "scoring_func", None) != "softmax" \
            or not getattr(router, "renormalize", False) or getattr(router, "eplb_state", None) is not None:
        reasons.append(f"router {type(router).__name__} is not softmax top-k with renormalization")
    elif ex is not None and getattr(router, "top_k", None) != ex.top_k:
        reasons.append("router top_k differs from the experts'")
    if getattr(runner, "routed_scaling_factor", 1.0) != 1.0:
        reasons.append("routed_scaling_factor != 1")
    if getattr(runner, "gate", None) is None:
        reasons.append("runner holds no gate")
    if getattr(block, "is_sequence_parallel", False) or getattr(block, "tp_size", 1) != 1 \
            or getattr(block, "ep_size", 1) != 1 or getattr(block, "enable_eplb", False):
        reasons.append("parallel MoE")
    if getattr(block, "replicate_shared_expert", False):
        reasons.append("replicated shared expert")
    if reasons:
        logger.info("exl3rocm: %s: MoE block uses vLLM's path: %s", ENV, "; ".join(reasons))
        return None
    logger.info_once("exl3rocm: %s=1: Qwen4 MoE blocks run the fused decode path (EXL3_MOE_DECODE=0 to disable)", ENV)
    return ex


def install():
    if os.environ.get(ENV, "1") == "0":
        return
    try:
        from vllm.models.qwen4_exp.amd import model as qmodel
    except Exception as e:  # pragma: no cover
        logger.info("exl3rocm: %s: Qwen4 model not importable (%s)", ENV, e)
        return
    cls = qmodel.Qwen4ExpSparseMoeBlock
    if getattr(cls, "_exl3_moe_decode", False):
        return
    orig = cls.forward

    def forward(self, hidden_states, already_sequence_parallel: bool = False):
        st = self.__dict__.get("_exl3_md")
        if st is None:
            st = self.__dict__["_exl3_md"] = (_eligible(self),)
        ex = st[0]
        T = hidden_states.shape[0] if hidden_states.dim() == 2 else -1
        if ex is None or already_sequence_parallel or T < 1 or not ex.decode_ready(T):
            return orig(self, hidden_states, already_sequence_parallel)
        x = hidden_states
        runner = self.experts
        logits, _ = runner.gate(x)
        se = self.shared_expert
        gu, _ = se.gate_up_proj(x)
        shared, _ = se.down_proj(se.act_fn(gu))
        return ex.forward_decode(x, logits, shared, se.expert_gate.weight)

    cls.forward = forward
    cls._exl3_moe_decode = True
