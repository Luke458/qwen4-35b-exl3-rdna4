"""EXL3_HC_DECODE=1 (default): Qwen4 hyper-connection mixing at decode in three kernels instead of five.

GatedResidual.combine_and_mix (vllm/models/qwen4_exp/amd/hyperconnection.py) runs, per call:
    hc_combine_norm -> down(+inject) GEMM [8192 -> 272] -> hc_silu -> up GEMM [256 -> 8192] -> hc_gate_mix
and `mix` the same without the combine. Five graph nodes, 80 calls per token; on the 9070 XT a graph node costs
at least ~2.4 us however small, so this chain is ~25 us per call, ~2 ms per token. For at most MAX_TOKENS rows:

  hc_up_mix               silu + up GEMV + gate_mix in one kernel (any down projection: dense or EXL3)
  hc_combine_norm_down    combine + grouped Gemma RMSNorm + the dense down(+inject) GEMV in one kernel
                          (only when the down projection is a plain fp16 weight, i.e. EXL3_HC_EXL3=0; opt-in,
                          EXL3_HC_FUSE_DOWN=1, as it measured slower than the two kernels it replaces)

The fp16 rounding points of the original chain are kept (combine result, normed input, silu output, gate
logits), so outputs match it up to GEMM summation order.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger

logger = init_logger("vllm.exl3rocm")

ENV = "EXL3_HC_DECODE"
MAX_TOKENS = int(os.environ.get("EXL3_HC_DECODE_MAX_TOKENS", "8"))
UP_BLOCK_H = int(os.environ.get("EXL3_HC_UP_BLOCK", "16"))
DOWN_BLOCK_N = int(os.environ.get("EXL3_HC_DOWN_BLOCK", "4"))
DOWN_CHUNK = 512
# hc_combine_norm_down: with it, EXL3_HC_EXL3=0 decode measured 78.7 tok/s vs 79.7 with none of this module and
# ~81.5 with hc_up_mix alone (64k profile, 2026-12-08); every program recomputes the 8192-wide norm. Opt-in.
FUSE_DOWN = os.environ.get("EXL3_HC_FUSE_DOWN", "0") == "1"

_k = None


def _kernels():
    global _k
    if _k is None:
        import triton
        import triton.language as tl

        @triton.jit
        def hc_up_mix(d_ptr, x_ptr, w_ptr, y_ptr, stride_d, stride_x, stride_y,
                      R: tl.constexpr, HC_DIM: tl.constexpr, HC: tl.constexpr, BLOCK_H: tl.constexpr):
            # y[h] = fp16(mean_s sigmoid(g[s*HC_DIM + h]) * x[s*HC_DIM + h]),
            # g = fp16(W_up @ fp16(silu(d[:R] / HC)))   (W_up [HC*HC_DIM, R] row-major)
            row = tl.program_id(0).to(tl.int64)
            h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
            j = tl.arange(0, R)
            lr = tl.load(d_ptr + row * stride_d + j).to(tl.float32) / HC
            lr = (lr * tl.sigmoid(lr)).to(tl.float16).to(tl.float32)
            acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for s in tl.static_range(HC):
                r = s * HC_DIM + h
                w = tl.load(w_ptr + r[:, None] * R + j[None, :]).to(tl.float32)
                g = tl.sum(w * lr[None, :], axis=1).to(tl.float16).to(tl.float32)
                xv = tl.load(x_ptr + row * stride_x + r).to(tl.float32)
                acc += tl.sigmoid(g) * xv
            tl.store(y_ptr + row * stride_y + h, (acc / HC).to(tl.float16))

        @triton.jit
        def hc_combine_norm_down(block_ptr, res_ptr, inj_ptr, nw_ptr, wd_ptr, out_ptr, xn_ptr, dn_ptr,
                                 stride_block, stride_res, stride_inj, stride_out, stride_xn, stride_dn,
                                 N_OUT, EPS, HC_DIM: tl.constexpr, HC: tl.constexpr, W_SHARED: tl.constexpr,
                                 BLOCK_N: tl.constexpr, CHUNK: tl.constexpr, NUM_NB):
            # out = fp16(res + block * 2 sigmoid(inj / HC)) per stream; xn = fp16(out * rrms_s * (1 + w));
            # dn[n] = fp16(W_down[n] . xn) for this program's BLOCK_N rows. Programs of output block 0 also
            # store out and xn (every program recomputes them; the residual reads hit L2).
            row = tl.program_id(0).to(tl.int64)
            nb = tl.program_id(1)
            K: tl.constexpr = HC * HC_DIM
            c = tl.arange(0, CHUNK)
            hp = tl.arange(0, 4)
            injv = tl.load(inj_ptr + row * stride_inj + hp, mask=hp < HC, other=0.0).to(tl.float32)
            injv = 2.0 * tl.sigmoid(injv / HC)
            # pass 1: per-stream sum of squares of the rounded combine
            ss = tl.zeros([4], dtype=tl.float32)
            for s in tl.static_range(HC):
                inj_s = tl.sum(tl.where(hp == s, injv, 0.0))
                acc = 0.0
                for k0 in tl.static_range(0, HC_DIM, CHUNK):
                    b = tl.load(block_ptr + row * stride_block + k0 + c).to(tl.float32)
                    r = tl.load(res_ptr + row * stride_res + s * HC_DIM + k0 + c).to(tl.float32)
                    o = (r + b * inj_s).to(tl.float16).to(tl.float32)
                    acc += tl.sum(o * o)
                ss = tl.where(hp == s, acc, ss)
            rrms = tl.rsqrt(ss / HC_DIM + EPS)
            # pass 2: normed chunks, the down GEMV for this program's rows
            n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
            nmask = n < N_OUT
            dacc = tl.zeros([BLOCK_N], dtype=tl.float32)
            for s in tl.static_range(HC):
                inj_s = tl.sum(tl.where(hp == s, injv, 0.0))
                rr = tl.sum(tl.where(hp == s, rrms, 0.0))
                for k0 in tl.static_range(0, HC_DIM, CHUNK):
                    kk = s * HC_DIM + k0 + c
                    b = tl.load(block_ptr + row * stride_block + k0 + c).to(tl.float32)
                    r = tl.load(res_ptr + row * stride_res + kk).to(tl.float32)
                    o16 = (r + b * inj_s).to(tl.float16)
                    if W_SHARED:
                        w = tl.load(nw_ptr + k0 + c).to(tl.float32)
                    else:
                        w = tl.load(nw_ptr + kk).to(tl.float32)
                    y = o16.to(tl.float32) * rr
                    y16 = (y + y * w).to(tl.float16)
                    if nb == 0:
                        tl.store(out_ptr + row * stride_out + kk, o16)
                        tl.store(xn_ptr + row * stride_xn + kk, y16)
                    wd = tl.load(wd_ptr + n[:, None] * K + kk[None, :], mask=nmask[:, None], other=0.0)
                    dacc += tl.sum(wd.to(tl.float32) * y16.to(tl.float32)[None, :], axis=1)
            tl.store(dn_ptr + row * stride_dn + n, dacc.to(tl.float16), mask=nmask)

        _k = (hc_up_mix, hc_combine_norm_down)
    return _k


def up_mix(down_and_injection, xn, w_up, hc_count, lowrank):
    """silu(lowrank part) -> up GEMV -> gate_mix. Returns block_input [M, hidden]."""
    M, D = xn.shape
    hc_dim = D // hc_count
    y = torch.empty((M, hc_dim), dtype=torch.float16, device=xn.device)
    _kernels()[0][(M, hc_dim // UP_BLOCK_H)](
        down_and_injection, xn, w_up, y, down_and_injection.stride(0), xn.stride(0), y.stride(0),
        R=lowrank, HC_DIM=hc_dim, HC=hc_count, BLOCK_H=UP_BLOCK_H)
    return y


def combine_norm_down(residual, block_output, injection, norm_w, w_down, eps, hc_count):
    """hc_combine_norm + down(+inject) GEMV. Returns (new residual, xn, down output [M, rows of w_down])."""
    M, D = residual.shape
    hc_dim = D // hc_count
    n_out = w_down.shape[0]
    out = torch.empty_like(residual)
    xn = torch.empty_like(residual)
    dn = torch.empty((M, n_out), dtype=torch.float16, device=residual.device)
    nnb = (n_out + DOWN_BLOCK_N - 1) // DOWN_BLOCK_N
    _kernels()[1][(M, nnb)](
        block_output, residual, injection, norm_w, w_down, out, xn, dn,
        block_output.stride(0), residual.stride(0), injection.stride(0), out.stride(0), xn.stride(0), dn.stride(0),
        n_out, eps, HC_DIM=hc_dim, HC=hc_count, W_SHARED=norm_w.numel() == hc_dim,
        BLOCK_N=DOWN_BLOCK_N, CHUNK=DOWN_CHUNK, NUM_NB=nnb)
    return out, xn, dn


def _plain_weight(mod):
    w = getattr(mod, "weight", None)
    qm = getattr(mod, "quant_method", None)
    if not isinstance(w, torch.Tensor) or w.dtype != torch.float16 or not w.is_contiguous() or w.dim() != 2:
        return None
    if qm is not None and type(qm).__name__ != "UnquantizedLinearMethod":
        return None
    return w


def _state(hc):
    st = hc.__dict__.get("_exl3_hcd")
    if st is None:
        w_up = _plain_weight(hc.input_mix_weight_up)
        down = getattr(hc, "input_mix_weight_down_block_inject", None) if hc.use_combine \
            else getattr(hc, "input_mix_weight_down", None)
        w_down = _plain_weight(down) if down is not None and FUSE_DOWN else None
        ok = (w_up is not None and tuple(w_up.shape) == (hc.hyper_hidden_size, hc.hc_lowrank)
              and hc.hc_lowrank & (hc.hc_lowrank - 1) == 0 and hc.hc_count <= 4
              and (hc.hidden_size // UP_BLOCK_H) * UP_BLOCK_H == hc.hidden_size
              and hc.hidden_size % DOWN_CHUNK == 0 and not hc.hc_two_stage_max_tokens)
        if w_down is not None and tuple(w_down.shape)[1] != hc.hyper_hidden_size:
            w_down = None
        st = hc.__dict__["_exl3_hcd"] = (ok, w_up, w_down)
        if ok:
            logger.info_once("exl3rocm: %s=1: Qwen4 hyper-connection mixing fused at decode (<= %d tokens)%s", ENV,
                             MAX_TOKENS, ", with the down projection" if w_down is not None else "")
        else:
            logger.info("exl3rocm: %s: a hyper-connection uses vLLM's path (up weight not plain fp16 [%d, %d])",
                        ENV, hc.hyper_hidden_size, hc.hc_lowrank)
    return st


def install():
    if os.environ.get(ENV, "1") == "0":
        return
    try:
        from vllm.models.qwen4_exp.amd import hyperconnection as hcm
        from vllm.models.qwen4_exp.amd.ops.hc import grouped_gemma_rmsnorm
    except Exception as e:  # pragma: no cover
        logger.info("exl3rocm: %s: Qwen4 hyper-connections not importable (%s)", ENV, e)
        return
    cls = hcm.GatedResidual
    if getattr(cls, "_exl3_hc_decode", False):
        return
    orig_mix, orig_cm = cls.mix, cls.combine_and_mix

    def _down(self, xn):
        if self.use_combine:
            d = self.input_mix_weight_down_block_inject(xn)
            return d, d[:, self.hc_lowrank:self.hc_lowrank + self.hc_count]
        return self.input_mix_weight_down(xn), None

    def mix(self, hidden_states):
        ok, w_up, _ = _state(self)
        if not ok or hidden_states.dim() != 2 or not 1 <= hidden_states.shape[0] <= MAX_TOKENS \
                or hidden_states.dtype != torch.float16:
            return orig_mix(self, hidden_states)
        xn = grouped_gemma_rmsnorm(hidden_states, self.hc_norm.weight, self.config.rms_norm_eps, self.hc_count)
        d, injection = _down(self, xn)
        return hidden_states, up_mix(d, xn, w_up, self.hc_count, self.hc_lowrank), injection

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        ok, w_up, w_down = _state(self)
        if not ok or hidden_states.dim() != 2 or not 1 <= hidden_states.shape[0] <= MAX_TOKENS \
                or hidden_states.dtype != torch.float16 or prev_block_output.stride(-1) != 1 \
                or prev_injection.stride(-1) != 1:
            return orig_cm(self, hidden_states, prev_block_output, prev_injection)
        if w_down is not None:
            hidden_states, xn, d = combine_norm_down(
                hidden_states, prev_block_output, prev_injection, self.hc_norm.weight, w_down,
                self.config.rms_norm_eps, self.hc_count)
            injection = d[:, self.hc_lowrank:self.hc_lowrank + self.hc_count] if self.use_combine else None
        else:
            from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm
            hidden_states, xn = hc_combine_norm(hidden_states, prev_block_output, prev_injection,
                                                self.hc_norm.weight, self.config.rms_norm_eps, self.hc_count)
            d, injection = _down(self, xn)
        return hidden_states, up_mix(d, xn, w_up, self.hc_count, self.hc_lowrank), injection

    cls.mix = mix
    cls.combine_and_mix = combine_and_mix
    cls._exl3_hc_decode = True
