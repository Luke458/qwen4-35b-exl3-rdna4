"""Qwen4 MoE (Qwen4ExpForConditionalGeneration on vLLM main) helpers for EXL3 checkpoints.

vLLM builds the hyper-connection projections with quant_config=None (models/qwen4_exp/amd/
hyperconnection.py), and the merged ``input_mix_weight_down_block_inject`` mixes the checkpoint's
EXL3 ``input_mix_weight_down`` with a dense bf16 ``block_inject_weight`` plus padding rows, so those
groups cannot stay EXL3. ``dequant_hc_weights`` turns them into dense ``<base>.weight`` tensors in the
checkpoint stream, before vLLM's name mapping, so the model's own stacked-param rules apply unchanged.
Cost: ~0.65 GiB of fp16 instead of ~0.33 GiB EXL3 (measured layout, experiments/0030-vllm-main).

``EXL3_HC_EXL3`` keeps some of them EXL3 instead (``hc_exl3_mode``):
- ``down``: the merged down+inject module runs the EXL3 ``input_mix_weight_down`` group through the
  EXL3 linear op and the 16 dense rows (4 inject + 12 padding) through a small dense GEMM, in one opaque
  op (``exl3rocm::linear_dense_tail``). -160 MiB, ~1.6 us per module at decode.
- ``all``: ``input_mix_weight_up`` too (Exl3LinearMethod). Another -160 MiB, but the regular EXL3 kernel
  is slow at k=256 (24 us vs 10 us dense per module at decode, ~9% decode): opt-in.
- ``0``: everything dense (the old behaviour).
"""

from __future__ import annotations

import logging
import math
import os
import re
from typing import Iterable, Iterator

import torch

logger = logging.getLogger("vllm.exl3rocm")
HAD_DIM = 128  # exllamav3 had_k = had_n = 128 (plain Sylvester order)
_HC = re.compile(r"^(.*hyper_connection\.input_mix_weight_(?:down|up))\.(trellis|suh|svh|mcg|mul1)$")
_had_cache: dict[tuple, torch.Tensor] = {}


def _hadamard(device, dtype=torch.float32) -> torch.Tensor:
    key = (str(device), dtype)
    if key not in _had_cache:
        h = torch.ones(1, 1, dtype=dtype)
        while h.shape[0] < HAD_DIM:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _had_cache[key] = (h / math.sqrt(HAD_DIM)).to(device)
    return _had_cache[key]


def exl3_dequant(group: dict[str, torch.Tensor], device="cuda", out_dtype=torch.float16) -> torch.Tensor:
    """EXL3 tensor group (trellis [in/16, out/16, 16K] int16, suh [in], svh [out], mcg|mul1) ->
    dense weight in torch (out_features, in_features) layout. Mirrors LinearEXL3.get_weight_tensor."""
    import exllamav3_ext as ext

    trellis = group["trellis"].to(device)
    k, n = trellis.shape[0] * 16, trellis.shape[1] * 16
    K = trellis.shape[2] // 16
    w = torch.empty((k, n), dtype=torch.half, device=device)
    ext.reconstruct(w, trellis, K, "mcg" in group, "mul1" in group)
    had = _hadamard(device)
    w = (had @ w.float().view(-1, HAD_DIM, n)).view(k, n)
    w *= group["suh"].to(device).float().unsqueeze(1)
    w = (w.view(k, -1, HAD_DIM) @ had).view(k, n)
    w *= group["svh"].to(device).float().unsqueeze(0)
    return w.t().contiguous().to(out_dtype)


_HC_HOOKED = {"on": False}


def hc_exl3_mode() -> str:
    """'0' unless install_hc_exl3 hooked vLLM's HC module (the weights transform must agree with it)."""
    if not _HC_HOOKED["on"]:
        return "0"
    m = os.environ.get("EXL3_HC_EXL3", "0").strip().lower()
    if m in ("0", "off", "none", "dense", ""):
        return "0"
    if m in ("all", "2", "up"):
        return "all"
    return "down"


DOWN_INJECT = "input_mix_weight_down_block_inject"


def make_hc_transform(keep_down: bool, keep_up: bool):
    """weights_transform: EXL3 HC groups stay EXL3 where the module keeps them (down groups are renamed to
    the merged ``..._block_inject`` module, whose EXL3 method takes them as its only group), the rest
    become dense ``<base>.weight`` as in ``dequant_hc_weights``. Idempotent: renamed names no longer match."""
    def transform(weights):
        def kept():
            for name, tensor in weights:
                m = _HC.match(name)
                if m is not None:
                    base, part = m.groups()
                    if base.endswith("_down") and keep_down:
                        yield f"{base}_block_inject.{part}", tensor
                        continue
                    if base.endswith("_up") and keep_up:
                        yield name, tensor  # Exl3LinearMethod's own load targets
                        continue
                yield name, tensor
        return dequant_hc_weights(kept())
    return transform


@torch.library.custom_op("exl3rocm::linear_dense_tail", mutates_args=())
def linear_dense_tail(x: torch.Tensor, trellis: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor,
                      K: int, mcg: bool, mul1: bool, tail: torch.Tensor, active_tail: int = -1) -> torch.Tensor:
    """[EXL3 group | dense rows] as one merged linear: y[:, :n] = exl3(x), y[:, n:] = x @ tail.T.
    Opaque so traced code never concatenates (see ops.exl3_linear_groups). Graph-safe at decode/verify.
    `active_tail` (when >= 0) is the number of non-zero leading tail rows; remaining rows are zero-padded
    without reading them from DRAM (Qwen4's HC down+inject has 4 inject rows + 12 zero-pad rows)."""
    from .ops import MRF_MAX, MR_MAX, ROWWISE_MAX, _has_mr, _has_mrf, exl3_linear, ext, reserve_mr_counters
    E = ext()
    k = x.shape[-1]
    n, t = svh.shape[0], tail.shape[0]
    t_act = t if active_tail < 0 or active_tail > t else active_tail
    x2 = x.reshape(-1, k)
    if x2.dtype != torch.float16:
        x2 = x2.to(torch.float16)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.shape[0]
    y = torch.empty((M, n + t), dtype=torch.float16, device=x.device)
    if M == 0:
        return y.view(*x.shape[:-1], n + t)
    if M == 1:  # a column slice of one row is contiguous: the GEMV writes in place
        E.exl3_gemm(x2, trellis, y[:, :n], suh, torch.empty_like(x2), svh, -1, mcg, mul1, 0)
    elif M <= MRF_MAX and _has_mrf(E) and E.exl3_gemv_mr_fused(
            x2, [trellis], y[:, :n], [suh], [svh], K, mcg, mul1, 1, reserve_mr_counters(x.device)):
        pass  # wrote directly into strided column slice y[:, :n] (zero-copy)
    elif M <= ROWWISE_MAX and not (M <= MR_MAX and _has_mr(E) and E.exl3_gemv_mr_supported(M, k, n, K, mcg, mul1)):
        xh = torch.empty_like(x2)
        for r in range(M):
            E.exl3_gemm(x2[r:r + 1], trellis, y[r:r + 1, :n], suh, xh[r:r + 1], svh, -1, mcg, mul1, 0)
    else:
        y[:, :n].copy_(exl3_linear(x2, trellis, suh, svh, K, mcg, mul1))
    if M <= 8 and _tail_kernel() is not None:
        if t_act == 0:
            y[:, n:].zero_()
        else:
            pad_blk = 1 << max(0, (t - t_act) - 1).bit_length() if t > t_act else 1
            _tail_kernel()[(M, t_act)](
                x2, tail, y, n, t_act, t, k, x2.stride(0), tail.stride(0), y.stride(0),
                BLOCK=2048, PAD_BLK=pad_blk, num_warps=8)
    else:
        if t_act == 0:
            y[:, n:].zero_()
        elif t_act < t:
            y[:, n:n + t_act].copy_(_tail_gemm(x2, tail[:t_act]))
            y[:, n + t_act:].zero_()
        else:
            y[:, n:].copy_(_tail_gemm(x2, tail))
    return y.view(*x.shape[:-1], n + t)


_TAIL = {}


def _tail_kernel():
    """Triton: y[m, n0 + r] = x[m] . tail[r] (fp32 accumulate) for the `t_act` active rows, written in place,
    and zero-fills any trailing padding rows [t_act, t_tot) without reading them from DRAM."""
    if "k" not in _TAIL:
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def _tail_dot(x_ptr, w_ptr, y_ptr, n0, t_act, t_tot, K, sx, sw, sy,
                          BLOCK: tl.constexpr, PAD_BLK: tl.constexpr):
                m = tl.program_id(0).to(tl.int64)
                r = tl.program_id(1).to(tl.int64)
                acc = tl.zeros((BLOCK,), dtype=tl.float32)
                for k0 in range(0, K, BLOCK):
                    o = k0 + tl.arange(0, BLOCK)
                    msk = o < K
                    xv = tl.load(x_ptr + m * sx + o, mask=msk, other=0.0).to(tl.float32)
                    wv = tl.load(w_ptr + r * sw + o, mask=msk, other=0.0).to(tl.float32)
                    acc += xv * wv
                tl.store(y_ptr + m * sy + n0 + r, tl.sum(acc, axis=0).to(tl.float16))
                if r == 0 and t_act < t_tot:
                    po = tl.arange(0, PAD_BLK)
                    pm = (t_act + po) < t_tot
                    tl.store(y_ptr + m * sy + n0 + t_act + po, tl.zeros((PAD_BLK,), dtype=tl.float16), mask=pm)

            _TAIL["k"] = _tail_dot
        except Exception:  # noqa: BLE001
            _TAIL["k"] = None
    return _TAIL["k"]


def _tail_gemm(x2: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    # hipBLASLt picks a 48 us kernel for [1 x 8192] @ [8192 x 16]; vLLM's ROCm skinny GEMM takes 5.5 us
    if x2.is_cuda and x2.shape[0] <= 16:
        try:
            from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
            return rocm_unquantized_gemm_impl(x2, tail)
        except ImportError:
            pass
    return torch.nn.functional.linear(x2, tail)


@linear_dense_tail.register_fake
def _(x, trellis, suh, svh, K, mcg, mul1, tail, active_tail=-1):
    return x.new_empty((*x.shape[:-1], svh.shape[0] + tail.shape[0]), dtype=torch.float16)


def install_hc_exl3(get_quant_config):
    """Make vLLM's HC projections take the EXL3 quant config where the checkpoint has EXL3 groups and
    EXL3_HC_EXL3 keeps them (hyperconnection.py hard-codes quant_config=None). Rebinds the two Linear
    classes in that module's namespace to subclasses, so isinstance checks there still hold."""
    try:
        from vllm.models.qwen4_exp.amd import hyperconnection as hcmod
    except Exception:  # noqa: BLE001
        return False
    if getattr(hcmod, "_exl3_hc", False):
        _HC_HOOKED["on"] = True
        return True
    Merged, Replicated = hcmod.MergedColumnParallelLinear, hcmod.ReplicatedLinear

    def qc_for(prefix, member):
        mode = hc_exl3_mode()
        if mode == "0" or (member.endswith("_up") and mode != "all"):
            return None
        qc = get_quant_config()
        if qc is None or not hasattr(qc, "_key"):
            return None
        base = prefix.rpartition(".")[0]
        return qc if qc._key(f"{base}.{member}") in qc.modules else None

    class HCMergedColumnParallelLinear(Merged):
        def __init__(self, *a, quant_config=None, prefix="", **kw):
            note_vllm_config()
            if prefix.endswith(DOWN_INJECT):
                quant_config = qc_for(prefix, "input_mix_weight_down") or quant_config
            super().__init__(*a, quant_config=quant_config, prefix=prefix, **kw)

    class HCReplicatedLinear(Replicated):
        def __init__(self, *a, quant_config=None, prefix="", **kw):
            if prefix.endswith("hyper_connection.input_mix_weight_up"):
                quant_config = qc_for(prefix, "input_mix_weight_up") or quant_config
            super().__init__(*a, quant_config=quant_config, prefix=prefix, **kw)

    hcmod.MergedColumnParallelLinear = HCMergedColumnParallelLinear
    hcmod.ReplicatedLinear = HCReplicatedLinear
    hcmod._exl3_hc = True
    _HC_HOOKED["on"] = True
    return True


def dequant_hc_weights(weights: Iterable[tuple[str, torch.Tensor]], device="cuda",
                       out_dtype=torch.float16) -> Iterator[tuple[str, torch.Tensor]]:
    """weights_transform: replace EXL3 hyper-connection groups by dense ``<base>.weight``.

    Idempotent (dense names pass through), so it is safe when nested AutoWeightsLoaders apply the
    quant config's mapper more than once. Buffers partial groups across checkpoint files.
    ``hyper_connection_mixer.*`` is dense in the checkpoint and does not match the pattern."""
    pending: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in weights:
        m = _HC.match(name)
        if m is None:
            yield name, tensor
            continue
        base, part = m.groups()
        group = pending.setdefault(base, {})
        group[part] = tensor
        if {"trellis", "suh", "svh"} <= group.keys() and ({"mcg", "mul1"} & group.keys()):
            del pending[base]
            yield f"{base}.weight", exl3_dequant(group, device, out_dtype)
    if pending:
        raise RuntimeError(f"incomplete EXL3 hyper-connection groups: {sorted(pending)}")


_QSA_LOGITS = {"buf": None, "limits": None}


def _qsa_logits_limits(compress_ratio: int):
    """(max rows, max columns) a QSA scoring call can ask for: rows <= max_num_batched_tokens, columns <=
    ceil(max_model_len / compress_ratio). Captured from the vLLM config the first time it is visible."""
    if _QSA_LOGITS["limits"] is None:
        note_vllm_config()
    lim = _QSA_LOGITS["limits"]
    return None if lim is None else (lim[0], -(-lim[1] // compress_ratio))


def note_vllm_config():
    """Remember (max_num_batched_tokens, max_model_len) while vLLM's config is current (model construction);
    the forward pass runs without it."""
    if _QSA_LOGITS["limits"] is not None:
        return
    try:
        from vllm.config import get_current_vllm_config_or_none
        cfg = get_current_vllm_config_or_none()
        if cfg is not None and cfg.model_config is not None:
            _QSA_LOGITS["limits"] = (cfg.scheduler_config.max_num_batched_tokens, cfg.model_config.max_model_len)
    except Exception:  # noqa: BLE001
        pass


_QSA_SCORE_NOSPEC = ("stride_logits_row", "num_rows", "num_columns", "num_requests")


def install_qsa_score_kernel_nospec():
    """One compiled QSA scoring kernel instead of one per call shape. Triton specializes integer arguments that
    equal 1 or divide by 16, and the scoring kernel's row count, column count, request count and logits row
    stride change from call to call (prompt length, MTP rows, warmup's one-token batches): a 64k run compiled 5
    to 6 variants, some of them mid-serving on a new prompt length, and the Triton cache held 225. Each variant
    also spilled a different amount (360-476 bytes per lane), and ROCr keeps the previous scratch buffer each
    time a dispatch needs a larger one. None of the four arguments sizes a loop or a vector access; prefill speed
    is unchanged (64k needle 1,473-1,530 tok/s before and after)."""
    if os.environ.get("EXL3_QSA_SCORE_NOSPEC", "1") == "0":
        return False
    try:
        import triton
        from vllm.models.qwen4_exp.amd.ops import qsa as qops
    except Exception:  # noqa: BLE001
        return False
    k = getattr(qops, "_qsa_mqa_paged_kernel", None)
    if k is None or getattr(k, "_exl3_nospec", False):
        return True
    names = [p.name for p in getattr(k, "params", [])]
    if not all(n in names for n in _QSA_SCORE_NOSPEC):
        logger.warning("exl3rocm: QSA scoring kernel signature changed; leaving its specialization alone")
        return False
    nk = triton.jit(do_not_specialize=list(_QSA_SCORE_NOSPEC))(k.fn)
    nk._exl3_nospec = True
    qops._qsa_mqa_paged_kernel = nk
    return True


def install_qsa_logits_buffer():
    """The QSA indexer's paged scoring (ops/qsa.py qsa_mqa_paged) allocates fp32 logits [rows, columns] per call,
    with columns = context / 4: one chunk step at 48k context is 47 MiB, and every prefill step asks for a
    slightly larger block than the cached ones, so the caching allocator maps a new segment every step or two
    (+330 MiB reserved over a 48k prefill without the trim hook; the trim hook instead set off an unexplained
    +4 MiB-per-step growth outside torch). Serve those logits from one persistent buffer sized for the largest
    call (max_num_batched_tokens rows x max_model_len / ratio columns, capped like vLLM's 128 MiB chunking), so
    the size never changes. Eager prefill calls only (rows > 16, not capturing); everything else as before."""
    try:
        from vllm.models.qwen4_exp.amd.ops import qsa as qops
    except Exception:  # noqa: BLE001
        return False
    if getattr(qops, "_exl3_logits_buf", False):
        return True
    orig = qops.qsa_mqa_paged
    real_torch = qops.torch
    if os.environ.get("EXL3_QSA_LOGITS_MIB") and hasattr(qops, "_LOGITS_WORKSPACE_BYTES"):
        # vLLM's per-call chunking limit, and with it this buffer: smaller splits a prefill's indexer scoring
        # into more calls over fewer rows (serve-qwen4.sh sets 32)
        qops._LOGITS_WORKSPACE_BYTES = int(float(os.environ["EXL3_QSA_LOGITS_MIB"]) * 2**20)
    cap_bytes = getattr(qops, "_LOGITS_WORKSPACE_BYTES", 128 * 2**20)

    class _Proxy:  # torch, except that the logits allocation of this one call is a view of the buffer
        def __init__(self, shape, view):
            self.shape, self.view = shape, view

        def __getattr__(self, k):
            return getattr(real_torch, k)

        def empty(self, *args, **kw):
            if self.view is not None and len(args) == 1 and tuple(args[0]) == self.shape \
                    and kw.get("dtype") is real_torch.float32:
                v, self.view = self.view, None
                return v
            return real_torch.empty(*args, **kw)

    def qsa_mqa_paged(q, k_cache, page_table, token_to_req, query_positions, sequence_lengths, compress_ratio,
                      num_columns=None, *args, **kw):
        rows = q.shape[0]
        columns = page_table.shape[1] * k_cache.shape[1] if num_columns is None else num_columns
        if rows <= 16 or not columns or real_torch.cuda.is_current_stream_capturing():
            return orig(q, k_cache, page_table, token_to_req, query_positions, sequence_lengths, compress_ratio,
                        num_columns, *args, **kw)
        buf = _QSA_LOGITS["buf"]
        if buf is not None and rows * columns > buf.numel() and _QSA_LOGITS["limits"] is None:
            buf = _QSA_LOGITS["buf"] = None  # limits unknown: grow (each growth is a new block, as before)
        if buf is None:
            lim = _qsa_logits_limits(compress_ratio)
            max_rows, max_cols = lim if lim is not None else (rows, columns)
            max_cols = max(max_cols, columns)
            # vLLM chunks rows so one call stays under cap_bytes (one row at least)
            numel = min(max(max_rows, rows) * max_cols, max(cap_bytes // 4, max_cols))
            buf = _QSA_LOGITS["buf"] = real_torch.empty(numel, dtype=real_torch.float32, device=q.device)
            logger.info("exl3rocm: QSA logits buffer %.1f MiB (%d rows x %d columns max)", numel * 4 / 2**20,
                        max_rows, max_cols)
        if rows * columns > buf.numel():
            return orig(q, k_cache, page_table, token_to_req, query_positions, sequence_lengths, compress_ratio,
                        num_columns, *args, **kw)
        qops.torch = _Proxy((rows, columns), buf[: rows * columns].view(rows, columns))
        try:
            return orig(q, k_cache, page_table, token_to_req, query_positions, sequence_lengths, compress_ratio,
                        num_columns, *args, **kw)
        finally:
            qops.torch = real_torch

    qops.qsa_mqa_paged = qsa_mqa_paged
    qops._exl3_logits_buf = True
    return True
