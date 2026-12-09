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
ENV_UP_INT8 = "EXL3_HC_UP_INT8"
ENV_DOWN_INT8 = "EXL3_HC_DOWN_INT8"
MAX_TOKENS = int(os.environ.get("EXL3_HC_DECODE_MAX_TOKENS", "8"))
UP_BLOCK_H = int(os.environ.get("EXL3_HC_UP_BLOCK", "16"))
DOWN_BLOCK_N = int(os.environ.get("EXL3_HC_DOWN_BLOCK", "4"))
DOWN_CHUNK = 512
# hc_combine_norm_down: with it, EXL3_HC_EXL3=0 decode measured 78.7 tok/s vs 79.7 with none of this module and
# ~81.5 with hc_up_mix alone (64k profile, 2026-12-08); every program recomputes the 8192-wide norm. Opt-in.
FUSE_DOWN = os.environ.get("EXL3_HC_FUSE_DOWN", "0") == "1"
# EXL3_HC_UP_INT8=1 (default): quantize the dequantized fp16 input_mix_weight_up [8192, 256] per-row to
# symmetric int8 + fp16 scale after loading. Halves hc_up DRAM traffic (340 -> 170 MB/step) and frees
# ~162 MiB of VRAM across the 81 HC sites (the checkpoint originally stored these weights as 8-bit EXL3).
UP_INT8 = os.environ.get(ENV_UP_INT8, "1") != "0"
# EXL3_HC_DOWN_INT8=1 (default when FUSE_DOWN=0): quantize dequantized fp16 hc_down [272, 8192] (when
# EXL3_HC_EXL3=0) to group-128 int8 via w8a16_linear. Frees ~178 MiB VRAM and runs in ~9.7 us across M=1..8
# (vs ~36.6 us in vLLM's swmmac_gemm at M=5..6 -> saves ~2.1 ms/step on DFlash2 N=5 and MTP-4!).
DOWN_INT8 = os.environ.get(ENV_DOWN_INT8, "1") != "0" and not FUSE_DOWN

_k = None
_dequant_buf: dict = {}


def _up_dequant_buf(device, shape):
    """Shared 4 MiB fp16 scratch for prefill/eager linear calls on int8-quantized hc_up weights."""
    key = (torch.device(device), shape)
    buf = _dequant_buf.get(key)
    if buf is None:
        buf = _dequant_buf[key] = torch.empty(shape, dtype=torch.float16, device=device)
    return buf


def quantize_up_weight_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row int8 quantization of [N, R] fp16 weight -> (w_q int8 [N, R], scale fp16 [N])."""
    wf = w.float()
    scale = (wf.abs().amax(dim=1) / 127.0).clamp_min(1e-8)
    wq = torch.round(wf / scale[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
    return wq, scale.to(torch.float16).contiguous()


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
        def hc_up_mix_int8(d_ptr, x_ptr, wq_ptr, sc_ptr, y_ptr, stride_d, stride_x, stride_y,
                           R: tl.constexpr, HC_DIM: tl.constexpr, HC: tl.constexpr, BLOCK_H: tl.constexpr):
            row = tl.program_id(0).to(tl.int64)
            h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
            j = tl.arange(0, R)
            lr = tl.load(d_ptr + row * stride_d + j).to(tl.float32) / HC
            lr = (lr * tl.sigmoid(lr)).to(tl.float16).to(tl.float32)
            acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for s in tl.static_range(HC):
                r = s * HC_DIM + h
                w = tl.load(wq_ptr + r[:, None] * R + j[None, :]).to(tl.float32)
                sc = tl.load(sc_ptr + r).to(tl.float32)
                g = (tl.sum(w * lr[None, :], axis=1) * sc).to(tl.float16).to(tl.float32)
                xv = tl.load(x_ptr + row * stride_x + r).to(tl.float32)
                acc += tl.sigmoid(g) * xv
            tl.store(y_ptr + row * stride_y + h, (acc / HC).to(tl.float16))

        @triton.jit
        def hc_up_mix_mr(d_ptr, x_ptr, w_ptr, sc_ptr, y_ptr, stride_d, stride_x, stride_y,
                         M_CONST: tl.constexpr, M_PAD: tl.constexpr, IS_INT8: tl.constexpr,
                         R: tl.constexpr, HC_DIM: tl.constexpr, HC: tl.constexpr, BLOCK_H: tl.constexpr):
            # Multi-row (2 <= M <= 8): load each W_up tile ONCE and reuse it across all M_CONST rows.
            h = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
            j = tl.arange(0, R)
            m_offs = tl.arange(0, M_PAD)
            acc = tl.zeros([M_PAD, BLOCK_H], dtype=tl.float32)
            for s in tl.static_range(HC):
                r = s * HC_DIM + h
                w = tl.load(w_ptr + r[:, None] * R + j[None, :]).to(tl.float32)
                if IS_INT8:
                    sc = tl.load(sc_ptr + r).to(tl.float32)
                for mi in tl.static_range(M_CONST):
                    lr = tl.load(d_ptr + mi * stride_d + j).to(tl.float32) / HC
                    lr = (lr * tl.sigmoid(lr)).to(tl.float16).to(tl.float32)
                    dot = tl.sum(w * lr[None, :], axis=1)
                    if IS_INT8:
                        dot = dot * sc
                    g = dot.to(tl.float16).to(tl.float32)
                    xv = tl.load(x_ptr + mi * stride_x + r).to(tl.float32)
                    contrib = tl.sigmoid(g) * xv
                    acc = tl.where(m_offs[:, None] == mi, acc + contrib[None, :], acc)
            tl.store(y_ptr + m_offs[:, None] * stride_y + h[None, :], (acc / HC).to(tl.float16),
                     mask=(m_offs < M_CONST)[:, None])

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

        _k = (hc_up_mix, hc_combine_norm_down, hc_up_mix_int8, hc_up_mix_mr)
    return _k


def up_mix(down_and_injection, xn, w_up, hc_count, lowrank):
    """silu(lowrank part) -> up GEMV -> gate_mix. Returns block_input [M, hidden].
    `w_up` is either an fp16 [HC*H, R] tensor or an int8 (w_q, scale) pair."""
    M, D = xn.shape
    hc_dim = D // hc_count
    y = torch.empty((M, hc_dim), dtype=torch.float16, device=xn.device)
    ks = _kernels()
    is_int8 = isinstance(w_up, tuple)
    if M == 1:
        nw = 8 if UP_BLOCK_H >= 16 else 4
        if is_int8:
            wq, sc = w_up
            ks[2][(1, hc_dim // UP_BLOCK_H)](
                down_and_injection, xn, wq, sc, y,
                down_and_injection.stride(0), xn.stride(0), y.stride(0),
                R=lowrank, HC_DIM=hc_dim, HC=hc_count, BLOCK_H=UP_BLOCK_H, num_warps=nw)
        else:
            ks[0][(1, hc_dim // UP_BLOCK_H)](
                down_and_injection, xn, w_up, y,
                down_and_injection.stride(0), xn.stride(0), y.stride(0),
                R=lowrank, HC_DIM=hc_dim, HC=hc_count, BLOCK_H=UP_BLOCK_H, num_warps=nw)
    else:
        m_pad = 1 << (M - 1).bit_length()
        bh = 8 if (is_int8 and M in (3, 4) and UP_BLOCK_H == 16 and hc_dim % 8 == 0) else UP_BLOCK_H
        if is_int8:
            wq, sc = w_up
            ks[3][(hc_dim // bh,)](
                down_and_injection, xn, wq, sc, y,
                down_and_injection.stride(0), xn.stride(0), y.stride(0),
                M_CONST=M, M_PAD=m_pad, IS_INT8=True,
                R=lowrank, HC_DIM=hc_dim, HC=hc_count, BLOCK_H=bh, num_warps=4)
        else:
            ks[3][(hc_dim // bh,)](
                down_and_injection, xn, w_up, w_up, y,
                down_and_injection.stride(0), xn.stride(0), y.stride(0),
                M_CONST=M, M_PAD=m_pad, IS_INT8=False,
                R=lowrank, HC_DIM=hc_dim, HC=hc_count, BLOCK_H=bh, num_warps=4)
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


def _down_module(hc):
    return getattr(hc, "input_mix_weight_down_block_inject", None) if getattr(hc, "use_combine", False) \
        else getattr(hc, "input_mix_weight_down", None)


def _host_weight(mod):
    """Give an fp16 weight that will be quantized to int8 after loading a host-memory parameter from construction
    on: loading fills it on the host and quantization stages one site at a time through the GPU. Quantizing GPU
    copies instead left ~330 MiB of freed fp16 weights as holes in segments shared with the other parameters (the
    allocator cannot return them) and held all of them on the GPU at once while loading."""
    w = _plain_weight(mod) if mod is not None else None
    if w is None or not w.is_cuda:
        return
    mod._exl3_host_weight = w.device
    w.data = torch.empty(w.shape, dtype=w.dtype, device="cpu")  # same parameter (its weight_loader), host storage


def _restore_host_weight(mod):
    """A hosted weight that was not quantized (shape or setting declined) goes back to the GPU."""
    dev = mod.__dict__.pop("_exl3_host_weight", None) if mod is not None else None
    w = getattr(mod, "weight", None)
    if dev is not None and isinstance(w, torch.Tensor) and w.device.type == "cpu" and w.numel():
        w.data = w.data.to(dev)


def _on_gpu(mod, w):
    """The weight on its module's GPU (a hosted weight is staged; the copy is freed after quantization)."""
    dev = mod.__dict__.get("_exl3_host_weight")
    return w.data.to(dev) if dev is not None and not w.is_cuda else w.data


def _quantize_hc_up(hc):
    """Quantize GatedResidual.input_mix_weight_up to per-row symmetric int8 after weight load, freeing the
    fp16 parameter (~2 MiB net per HC site, ~162 MiB across Qwen4's 81 sites) and replacing its eager
    prefill forward with an in-place dequant into one shared 4 MiB buffer."""
    if not UP_INT8 or hc.__dict__.get("_exl3_up_int8") is not None:
        return
    mod = getattr(hc, "input_mix_weight_up", None)
    w = _plain_weight(mod) if mod is not None else None
    if w is None or not (w.is_cuda or "_exl3_host_weight" in mod.__dict__) \
            or tuple(w.shape) != (hc.hyper_hidden_size, hc.hc_lowrank):
        return
    if not (hc.hc_lowrank & (hc.hc_lowrank - 1) == 0 and hc.hc_count <= 4
            and (hc.hidden_size // UP_BLOCK_H) * UP_BLOCK_H == hc.hidden_size
            and hc.hidden_size % DOWN_CHUNK == 0 and not hc.hc_two_stage_max_tokens):
        return
    wq, sc = quantize_up_weight_int8(_on_gpu(mod, w))
    mod.register_buffer("_exl3_wq", wq, persistent=False)
    mod.register_buffer("_exl3_sc", sc, persistent=False)
    mod.weight = torch.nn.Parameter(torch.empty(0, dtype=torch.float16, device=wq.device), requires_grad=False)
    mod.__dict__.pop("_exl3_host_weight", None)
    hc.__dict__["_exl3_up_int8"] = (wq, sc)
    hc.__dict__.pop("_exl3_hcd", None)

    def _int8_forward(x):
        buf = _up_dequant_buf(wq.device, wq.shape)
        buf.copy_(wq)
        buf.mul_(sc.unsqueeze(1))
        out = torch.nn.functional.linear(x, buf)
        return (out, None) if getattr(mod, "return_bias", False) else out

    mod.forward = _int8_forward
    logger.info_once("exl3rocm: %s=1: Qwen4 hyper-connection up-projections quantized to per-row int8 "
                     "(halves hc_up bandwidth and frees ~162 MiB VRAM; %s=0 to disable)", ENV_UP_INT8, ENV_UP_INT8)


def _quantize_hc_down(hc):
    """Quantize dense fp16 GatedResidual down-projection [272, 8192] (when EXL3_HC_EXL3=0) to W8A16 g128 int8."""
    if not DOWN_INT8 or hc.__dict__.get("_exl3_down_int8"):
        return
    mod = _down_module(hc)
    w = _plain_weight(mod) if mod is not None else None
    if w is None or not (w.is_cuda or "_exl3_host_weight" in mod.__dict__):
        return
    n, k = w.shape
    from . import w8a16_linear
    if k % w8a16_linear.GROUP_SIZE != 0 or n < 16 or k < 1024:
        return
    with torch.no_grad():
        wq, sc_t = w8a16_linear.quantize_w8a16_g128(_on_gpu(mod, w))
        _, _, _, sk, _ = w8a16_linear._pick_config(16, n, k)
        if sk > 1:
            w8a16_linear.reserve_splitk_ws(wq.device, sk * 16 * n)
        mod.register_buffer("exl3_wq", wq, persistent=False)
        mod.register_buffer("exl3_sc_t", sc_t, persistent=False)
        mod.quant_method = w8a16_linear.W8A16G128LinearMethod()
        if "weight" in mod._parameters:
            del mod._parameters["weight"]
        mod.__dict__.pop("_exl3_host_weight", None)
    hc.__dict__["_exl3_down_int8"] = True
    hc.__dict__.pop("_exl3_hcd", None)
    logger.info_once("exl3rocm: %s=1: Qwen4 hyper-connection down-projections quantized to W8A16 g128 int8 "
                     "(frees ~178 MiB VRAM and eliminates M>=5 swmmac cliff; %s=0 to disable)",
                     ENV_DOWN_INT8, ENV_DOWN_INT8)


def _state(hc):
    st = hc.__dict__.get("_exl3_hcd")
    if st is None:
        up_int8 = hc.__dict__.get("_exl3_up_int8")
        if up_int8 is not None:
            w_up = up_int8
            up_shape = tuple(up_int8[0].shape)
        else:
            w_up = _plain_weight(hc.input_mix_weight_up)
            up_shape = tuple(w_up.shape) if w_up is not None else None
        down = getattr(hc, "input_mix_weight_down_block_inject", None) if hc.use_combine \
            else getattr(hc, "input_mix_weight_down", None)
        w_down = _plain_weight(down) if down is not None and FUSE_DOWN else None
        ok = (w_up is not None and up_shape == (hc.hyper_hidden_size, hc.hc_lowrank)
              and hc.hc_lowrank & (hc.hc_lowrank - 1) == 0 and hc.hc_count <= 4
              and (hc.hidden_size // UP_BLOCK_H) * UP_BLOCK_H == hc.hidden_size
              and hc.hidden_size % DOWN_CHUNK == 0 and not hc.hc_two_stage_max_tokens)
        if w_down is not None and tuple(w_down.shape)[1] != hc.hyper_hidden_size:
            w_down = None
        st = hc.__dict__["_exl3_hcd"] = (ok, w_up, w_down)
        if ok:
            logger.info_once("exl3rocm: %s=1: Qwen4 hyper-connection mixing fused at decode (<= %d tokens, %s)%s",
                             ENV, MAX_TOKENS, "int8" if up_int8 is not None else "fp16",
                             ", with the down projection" if w_down is not None else "")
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
    orig_post = cls.process_weights_after_loading
    orig_init = cls.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if not getattr(self, "hc_two_stage_max_tokens", 0):  # the two-stage path folds the fp16 down weight
            if UP_INT8:
                _host_weight(getattr(self, "input_mix_weight_up", None))
            if DOWN_INT8:
                _host_weight(_down_module(self))

    def process_weights_after_loading(self):
        orig_post(self)
        _quantize_hc_up(self)
        _quantize_hc_down(self)
        _restore_host_weight(getattr(self, "input_mix_weight_up", None))
        _restore_host_weight(_down_module(self))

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
        from . import moe_decode
        pend = moe_decode.take_pending(prev_block_output)  # a decode MoE block's combine, deferred to here
        ok, w_up, w_down = _state(self)
        if not ok or hidden_states.dim() != 2 or not 1 <= hidden_states.shape[0] <= MAX_TOKENS \
                or hidden_states.dtype != torch.float16 or prev_block_output.stride(-1) != 1 \
                or prev_injection.stride(-1) != 1:
            if pend is not None:
                pend[2]()
            return orig_cm(self, hidden_states, prev_block_output, prev_injection)
        if pend is not None and w_down is None:
            hidden_states, xn = moe_decode.moe_combine_hc_norm(pend, hidden_states, prev_injection,
                                                               self.hc_norm.weight, self.config.rms_norm_eps,
                                                               self.hc_count)
            d, injection = _down(self, xn)
            return hidden_states, up_mix(d, xn, w_up, self.hc_count, self.hc_lowrank), injection
        if pend is not None:
            pend[2]()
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

    orig_combine = cls.combine

    def combine(self, hidden_states, block_output, injection):
        from . import moe_decode
        moe_decode.flush_pending()  # a deferred MoE combine writes block_output first
        return orig_combine(self, hidden_states, block_output, injection)

    cls.__init__ = __init__
    cls.process_weights_after_loading = process_weights_after_loading
    cls.mix = mix
    cls.combine_and_mix = combine_and_mix
    cls.combine = combine
    from . import moe_decode
    moe_decode._consumer[0] = True
    cls._exl3_hc_decode = True
