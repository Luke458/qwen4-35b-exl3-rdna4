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

With fork patch 0009 (EXL3_MOE_SHARED_FUSED=1, default when the extension has it), a one-token step runs the
shared expert as extra slots of the routed expert launches: router GEMM -> route -> gate/up GEMV (routed and
shared) -> down GEMV (routed and shared, SiLU-mul in its prologue) -> combine. Every value is bitwise that of the
sequence above.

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
SHARED_ENV = "EXL3_MOE_SHARED_FUSED"
DEDUP_SHARED_ENV = "EXL3_MOE_DEDUP_SHARED"

_sf_buffers: dict = {}


class _SharedFused:
    """One-token MoE block in 4 kernels besides the router GEMM (fork patch 0009): route, one gate/up launch for
    the routed and shared experts, one down launch for both with the SiLU-mul in its input stage, combine.
    Bitwise equal to the shared expert's own GEMVs + vLLM silu_and_mul followed by Exl3Experts.forward_decode."""

    @classmethod
    def make(cls, block, ex):
        """An instance when the block's shared expert fits the fused launches, else None (reason logged)."""
        if os.environ.get(SHARED_ENV, "1") == "0":
            return None
        from .ops import ext
        E = ext()
        reasons = []
        if not hasattr(E, "exl3_moe_shared_mgemv"):
            reasons.append("extension without fork patch 0009")
        se = block.shared_expert
        gu, dn = getattr(se, "gate_up_proj", None), getattr(se, "down_proj", None)
        H, I = ex.H, ex.I
        if getattr(gu, "exl3_mgemm_ptrs", None) is None or list(getattr(gu, "exl3_n", [])) != [I, I]:
            reasons.append("shared gate/up is not an EXL3 gate+up pair of the experts' width")
        elif list(getattr(dn, "exl3_n", [])) != [H] or dn.exl3_trellis_0.shape[0] * 16 != I:
            reasons.append("shared down is not one EXL3 matrix [I -> H]")
        elif not (gu.exl3_is_mcg and not gu.exl3_is_mul1 and dn.exl3_is_mcg and not dn.exl3_is_mul1):
            reasons.append("shared expert codebook is not mcg")
        if type(getattr(se, "act_fn", None)).__name__ != "SiluAndMul":
            reasons.append(f"shared activation {type(getattr(se, 'act_fn', None)).__name__} is not SiluAndMul")
        if not (ex.gu_fusable and ex.cb_gate == (True, False) and ex.cb_up == (True, False)
                and ex.cb_down == (True, False)):
            reasons.append("routed experts' gate/up not fused or codebook not mcg")
        if not reasons and not (E.exl3_moe_shared_mgemv_supported(H, I, ex.K_gate, gu.exl3_K[0], True, False)
                                and E.exl3_moe_shared_mgemv_supported(I, H, ex.K_down, dn.exl3_K[0], True, False)):
            reasons.append(f"bits routed {ex.K_gate}/{ex.K_down}, shared {gu.exl3_K[0]}/{dn.exl3_K[0]} not built")
        if reasons:
            logger.info("exl3rocm: %s: one-token MoE keeps the separate shared expert: %s", SHARED_ENV,
                        "; ".join(reasons))
            return None
        logger.info_once("exl3rocm: %s=1: one-token MoE runs the shared expert inside the routed expert launches "
                         "(fork patch 0009)", SHARED_ENV)
        return cls(ex, gu, dn, E)

    def __init__(self, ex, gu, dn, E):
        dev = dn.exl3_trellis_0.device
        self.E = E
        self.K_gu, self.K_d = gu.exl3_K[0], dn.exl3_K[0]
        self.gu_ptrs = tuple(gu.exl3_mgemm_ptrs)
        self.dn_ptrs = tuple(torch.tensor([getattr(dn, f"exl3_{t}_0").data_ptr()], dtype=torch.long, device=dev)
                             for t in ("trellis", "suh", "svh"))
        key = (dev, ex.H, ex.I)
        if key not in _sf_buffers:
            # shared by the blocks of a device (they run one after another on one stream); the counters are
            # left zero by every launch
            _sf_buffers[key] = (torch.empty((2, ex.I), dtype=torch.float16, device=dev),
                                torch.empty((1, ex.H), dtype=torch.float16, device=dev),
                                torch.zeros(4096, dtype=torch.int32, device=dev),
                                torch.empty((16, ex.I), dtype=torch.float16, device=dev),
                                torch.empty((8, ex.H), dtype=torch.float16, device=dev))
        self.sh_gu, self.sh_out, self.counters, self.sh_gu_mr, self.sh_out_mr = _sf_buffers[key]
        assert (2 + 2 * ex.top_k) * (ex.I // 128) <= 4096 and (1 + ex.top_k) * (ex.H // 128) <= 4096
        self.has_dedup_shared = (
            os.environ.get(DEDUP_SHARED_ENV, "1") != "0"
            and hasattr(E, "exl3_mgemv_dedup_shared")
            and hasattr(E, "exl3_mgemv_dedup_shared_supported")
            and E.exl3_mgemv_dedup_shared_supported(ex.H, ex.I, ex.K_gate, self.K_gu, True, False)
            and E.exl3_mgemv_dedup_shared_supported(ex.I, ex.H, ex.K_down, self.K_d, True, False)
        )
        if self.has_dedup_shared:
            logger.info_once("exl3rocm: %s=1: multi-token MoE (T=2..8) fuses shared+routed dedup + Hadamards + SiLU",
                             DEDUP_SHARED_ENV)

    def can_mr(self, ex, T: int) -> bool:
        S = T * ex.top_k
        return (self.has_dedup_shared and 2 <= T <= 8 and ex._can_dedup(T)
                and (2 + 2 * S) * (ex.I // 128) <= self.counters.numel()
                and (1 + S) * (ex.H // 128) <= self.counters.numel())

    def forward_mr(self, ex, x, logits, gate_w):
        from .moe_ops import _triton_kernels, triton_cdiv
        T, H, I, k = x.shape[0], ex.H, ex.I, ex.top_k
        S = T * k
        if x.dtype != torch.float16:
            x = x.to(torch.float16)
        x = x.contiguous()
        ws = ex.ws
        w = ws.w[:T].view(T, k)
        lg = logits if logits.is_contiguous() else logits.contiguous()
        u_exp, u_cnt = ws.u_exp[:S], ws.u_cnt[:S]
        u_slot = ws.u_slot[:S * T].view(S, T)
        s_pad = max(16, 1 << (S - 1).bit_length())
        tk = _triton_kernels()
        tk[5][(1,)](lg, w, ws.idx, u_exp, u_cnt, u_slot,
                    T_CONST=T, E=ex.E, TOPK=k, S_PAD=s_pad, WRITE_IDX=False, num_warps=4)
        gu = ws.gu[:2 * S].view(2 * S, I)
        sh_gu = self.sh_gu_mr[:2 * T].view(2, T, I)
        ok = self.E.exl3_mgemv_dedup_shared(
            x, x, u_exp, u_cnt, u_slot,
            ex.ptr_gu[0], ex.ptr_gu[1], ex.ptr_gu[2],
            *self.gu_ptrs, gu, sh_gu, self.counters,
            T, k, ex.E, ex.K_gate, self.K_gu, True, False, False, 0.0)
        d = ws.d[:S].view(S, H)
        sh_out = self.sh_out_mr[:T]
        pd = ex.ptr["down"]
        ok = ok and self.E.exl3_mgemv_dedup_shared(
            gu, sh_gu, u_exp, u_cnt, u_slot,
            pd[0], pd[1], pd[2],
            *self.dn_ptrs, d, sh_out, self.counters,
            T, k, 0, ex.K_down, self.K_d, True, False, True, ex.act_limit)
        assert ok, "exl3rocm: fused dedup shared-expert MoE launch declined a checked shape"
        out = torch.empty((T, H), dtype=torch.float16, device=x.device)
        BLOCK = 256
        tk[3][(T, triton_cdiv(H, BLOCK))](
            d, w, out, sh_out, x, gate_w, H, out.stride(0), sh_out.stride(0), x.stride(0),
            K=k, BLOCK=BLOCK, HP=1 << (H - 1).bit_length())
        return out

    def __call__(self, ex, x, logits, gate_w):
        from .moe_ops import _triton_kernels, triton_cdiv
        H, I, k = ex.H, ex.I, ex.top_k
        S = k
        if x.dtype != torch.float16:
            x = x.to(torch.float16)
        x = x.contiguous()
        ws = ex.ws
        w = ws.w[:1].view(1, k)
        lg = logits if logits.is_contiguous() else logits.contiguous()
        tk = _triton_kernels()
        tk[2][(1,)](lg, w, ws.idx, S, E=ex.E, TOPK=k, DOUBLE=True)
        gu = ws.gu[:2 * S].view(2 * S, I)
        ok = self.E.exl3_moe_shared_mgemv(x, x, ws.idx[0, :2 * S], ex.ptr_gu[0], ex.ptr_gu[1], ex.ptr_gu[2],
                                          *self.gu_ptrs, gu, self.sh_gu, self.counters,
                                          ex.K_gate, self.K_gu, True, False, False, 0.0)
        d = ws.d[:S].view(S, H)
        pd = ex.ptr["down"]
        ok = ok and self.E.exl3_moe_shared_mgemv(gu, self.sh_gu, ws.idx[0, :S], pd[0], pd[1], pd[2],
                                                 *self.dn_ptrs, d, self.sh_out, self.counters,
                                                 ex.K_down, self.K_d, True, False, True, ex.act_limit)
        assert ok, "exl3rocm: fused shared-expert MoE launch declined a checked shape"
        out = torch.empty((1, H), dtype=torch.float16, device=x.device)
        BLOCK = 256
        tk[3][(1, triton_cdiv(H, BLOCK))](
            d, w, out, self.sh_out, x, gate_w, H, out.stride(0), self.sh_out.stride(0), x.stride(0),
            K=k, BLOCK=BLOCK, HP=1 << (H - 1).bit_length())
        return out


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
            ex = _eligible(self)
            st = self.__dict__["_exl3_md"] = (ex, _SharedFused.make(self, ex) if ex is not None else None)
        ex, sf = st
        T = hidden_states.shape[0] if hidden_states.dim() == 2 else -1
        if ex is None or already_sequence_parallel or T < 1 or not ex.decode_ready(T):
            return orig(self, hidden_states, already_sequence_parallel)
        x = hidden_states
        runner = self.experts
        logits, _ = runner.gate(x)
        if sf is not None:
            if T == 1:
                return sf(ex, x, logits, self.shared_expert.expert_gate.weight)
            if sf.can_mr(ex, T):
                return sf.forward_mr(ex, x, logits, self.shared_expert.expert_gate.weight)
        se = self.shared_expert
        gu, _ = se.gate_up_proj(x)
        shared, _ = se.down_proj(se.act_fn(gu))
        return ex.forward_decode(x, logits, shared, se.expert_gate.weight)

    cls.forward = forward
    cls._exl3_moe_decode = True
