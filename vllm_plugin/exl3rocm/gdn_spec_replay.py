"""EXL3_GDN_SPEC_REPLAY=1: GDN speculative decoding with one recurrent-state slot per layer instead of 1 + drafts.

For speculative decoding vLLM keeps a full fp32 recurrent state (2 MiB per Qwen4 GDN layer) for every draft
position, so the next step can resume from whichever draft the rejection sampler accepted. Every slot is a whole KV
block: with MTP-3 and prefix caching, 3 of each GDN layer's 6 blocks (93 of the 284 a 256k request needs, 198 MiB);
DFlash's 5 drafts take 155 blocks (329 MiB).

Here slot 0 holds the state after the window's first token, as before, and the fused decode kernel
(gdn_decode_fused) writes, in place of the draft states, what each draft token's recurrent step used (normalised k,
conv output v, decay, beta: 1 KiB per value head) to a small per-layer ring. The state after draft j is slot 0
advanced by ring rows 0..j-1, so:

- the decode kernel replays the accepted drafts (num_accepted - 1 rows) before its own window;
- with prefix caching, vLLM's two copies of a draft state, the block-boundary pre-copy before a step and the
  boundary snapshot after one, run with their recurrent-state copies off (the flags vLLM's own ReplaySSM uses) and
  `_materialize_kernel` writes slot 0 advanced by the same rows instead. Conv windows are vLLM's, unchanged.

The replayed arithmetic is the kernel's own per-token step on the same fp32 inputs: in the unit tests the window
outputs, slot 0 and the materialized columns are bitwise equal to the stored-state path. The rings take 3 MiB (MTP-3)
to 5 MiB (DFlash2 N=5) in all. One request at a time (max_num_seqs 1): the ring belongs to the layer.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from .gdn_decode_fused import _replay_ring

logger = init_logger("vllm.exl3rocm")
ENV = "EXL3_GDN_SPEC_REPLAY"
_STATE = {"active": False}
_IDX: dict = {}
_TABLES: dict = {}  # id(MambaSpecDecodeGPUContext) -> materializer tables (the context class has __slots__)


def active() -> bool:
    return _STATE["active"]


def _enabled(vllm_config) -> bool:
    from vllm.platforms import current_platform
    if os.environ.get(ENV, "1") == "0" or os.environ.get("EXL3_GDN_DECODE_FUSE", "1") == "0":
        return False
    if not current_platform.is_rocm() or vllm_config.num_speculative_tokens <= 0:
        return False
    if vllm_config.scheduler_config.max_num_seqs != 1 or vllm_config.cache_config.use_replayssm:
        return False
    if vllm_config.parallel_config.tensor_parallel_size != 1:
        return False
    hf = vllm_config.model_config.hf_text_config
    return "linear_attention" in (getattr(hf, "layer_types", None) or ())


def ring_for(layer) -> torch.Tensor:
    """The layer's ring [drafts, HV, K + V + 4] fp32, allocated on first use (never during graph capture)."""
    ring = getattr(layer, "_exl3_spec_ring", None)
    if ring is None:
        assert not torch.cuda.is_current_stream_capturing(), f"{ENV}: ring must exist before graph capture"
        hv, v, k = layer.num_v_heads // layer.tp_size, layer.head_v_dim, layer.head_k_dim
        ring = torch.zeros((layer.num_spec, hv, k + v + 4), dtype=torch.float32, device=layer.A_log.device)
        layer._exl3_spec_ring = ring
    return ring


@triton.jit
def _materialize_kernel(
    idx_mapping,
    a0,  # pre-copy: destination column per request slot; snapshot: accepted-token count (pre-reset)
    a1,  # source column (pre-copy: previous running column; snapshot: running column)
    a2,  # pre-copy: accepted-token bias; snapshot: computed tokens after the step
    ssm_addrs,  # [layers] int64 address of each GDN layer's recurrent state cache (fp32, 16-byte aligned)
    ssm_strides,  # [layers] int64 elements per block (multiple of 4)
    ring_addrs,  # [layers] int64 ring address (16-byte aligned)
    group_idx,  # [layers] int32 index into block_table_ptrs
    block_table_ptrs,  # [groups] int64
    bt_stride_req,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    RW: tl.constexpr,
    T_MAX: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    POST: tl.constexpr,
):
    """Write slot 0 advanced by `bias` ring rows to the destination column: what vLLM's mamba_utils copy of draft
    column `bias` does for the recurrent state (same decisions as precopy_mamba_align_fused_kernel and
    postprocess_mamba_fused_kernel / mamba_state_copy_boundary)."""
    b = tl.program_id(0)
    layer = tl.program_id(1)
    i_hv = tl.program_id(2)
    req = tl.load(idx_mapping + b)
    if req < 0:
        return
    if POST:
        acc = tl.load(a0 + req)
        src_col = tl.load(a1 + req)
        new_computed = tl.load(a2 + req)
        running = new_computed - acc + 1
        aligned = (new_computed // BLOCK_SIZE) * BLOCK_SIZE
        bias = aligned - running
        dst_col = aligned // BLOCK_SIZE - 1
        skip = (aligned < running) | ((dst_col == src_col) & (bias == 0))
    else:
        dst_col = tl.load(a0 + req)
        src_col = tl.load(a1 + req)
        bias = tl.load(a2 + req)
        # bias 0: the pre-copy's plain slot-0 copy is already right
        skip = (src_col < 0) | (src_col == dst_col) | (bias <= 0)
    if skip:
        return
    g = tl.load(group_idx + layer).to(tl.int64)
    bt = tl.load(block_table_ptrs + g).to(tl.pointer_type(tl.int32)) + req.to(tl.int64) * bt_stride_req
    src_blk = tl.load(bt + src_col).to(tl.int64)
    dst_blk = tl.load(bt + dst_col).to(tl.int64)
    # with the 16-byte alignment stated, the state loads vectorize as in gdn_decode_fused, so the replayed steps
    # reduce in the same order and match its states bit for bit (unhinted, ~5% of elements differ by an ulp)
    ssm = tl.multiple_of(tl.load(ssm_addrs + layer).to(tl.pointer_type(tl.float32)), 16)
    stride = tl.multiple_of(tl.load(ssm_strides + layer), 4)
    ring = tl.multiple_of(tl.load(ring_addrs + layer).to(tl.pointer_type(tl.float32)), 16)
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, V)
    p_h = (i_hv * V + o_v)[:, None] * K + o_k[None, :]
    h = tl.load(ssm + src_blk * stride + p_h, mask=src_blk > 0, other=0.0).to(tl.float32)  # as gdn_decode_fused
    h = _replay_ring(h, ring + i_hv * RW, tl.minimum(bias, T_MAX - 1), HV * RW, K, V, RW)
    tl.store(ssm + dst_blk * stride + p_h, h)


def _build_tables(ctx, kv_cache_config, forward_context) -> None:
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
    rows, shape = [], None
    for g_local, gid in enumerate(ctx.mamba_group_ids):
        for name in kv_cache_config.kv_cache_groups[gid].layer_names:
            layer = forward_context[name]
            if not isinstance(layer, QwenGatedDeltaNetAttention):
                continue
            ssm, ring = layer.kv_cache[1], ring_for(layer)
            assert ssm.dtype == torch.float32 and ssm.stride(3) == 1 and ssm.stride(1) == ssm.shape[2] * ssm.shape[3]
            assert shape in (None, (tuple(ssm.shape[1:]), ring.shape[0]))
            shape = (tuple(ssm.shape[1:]), ring.shape[0])
            assert ssm.data_ptr() % 16 == 0 and ssm.stride(0) % 4 == 0 and ring.data_ptr() % 16 == 0
            rows.append((ssm, ring, g_local))
    if not rows:
        _TABLES.pop(id(ctx), None)
        return
    dev = ctx.block_table_ptrs.device
    (hv, v, k), drafts = shape
    i64 = lambda xs: torch.tensor(xs, dtype=torch.int64, device=dev)
    _TABLES[id(ctx)] = dict(
        rings=[r for _, r, _ in rows],  # keep them alive with their addresses
        ssm_addrs=i64([s.data_ptr() for s, _, _ in rows]),
        ssm_strides=i64([s.stride(0) for s, _, _ in rows]),
        ring_addrs=i64([r.data_ptr() for _, r, _ in rows]),
        group_idx=torch.tensor([g for _, _, g in rows], dtype=torch.int32, device=dev),
        n=len(rows), HV=hv, K=k, V=v, T_MAX=drafts + 1)
    logger.info("exl3rocm: %s=1: %d GDN layers keep one recurrent-state slot for %d-token verify windows; accepted "
                "drafts are replayed from a %.0f KiB ring per layer (%s=0 to disable)", ENV, len(rows), drafts + 1,
                drafts * hv * (k + v + 4) * 4 / 1024, ENV)


def _materialize(ctx, num_reqs, idx_mapping, a0, a1, a2, post) -> None:
    t = _TABLES[id(ctx)]
    if idx_mapping is None:
        dev = a0.device
        idx_mapping = _IDX.get(dev)
        if idx_mapping is None or idx_mapping.numel() < num_reqs:
            idx_mapping = _IDX[dev] = torch.arange(max(num_reqs, 64), dtype=torch.int32, device=dev)
    _materialize_kernel[(num_reqs, t["n"], t["HV"])](
        idx_mapping, a0, a1, a2, t["ssm_addrs"], t["ssm_strides"], t["ring_addrs"], t["group_idx"],
        ctx.block_table_ptrs, ctx.block_table_stride_req,
        HV=t["HV"], K=t["K"], V=t["V"], RW=t["K"] + t["V"] + 4, T_MAX=t["T_MAX"], BLOCK_SIZE=ctx.block_size,
        POST=post, num_warps=4)
    if os.environ.get("EXL3_GDN_SPEC_REPLAY_DEBUG") == "1":  # syncs: tests only
        logger.info("exl3rocm: %s materialize %s req0 a0=%d a1=%d a2=%d", ENV, "post" if post else "pre",
                    a0[0].item(), a1[0].item(), a2[0].item())


def _install_ctx() -> None:
    from vllm.v1.worker import mamba_utils as mu
    cls = mu.MambaSpecDecodeGPUContext
    if getattr(cls, "_exl3_spec_replay", False):
        return
    orig_populate = cls._populate_metadata
    orig_precopy = cls.run_fused_precopy
    orig_post = cls.run_fused_postprocess_align

    def _populate_metadata(self, kv_cache_config, forward_context, *args, **kwargs):
        orig_populate(self, kv_cache_config, forward_context, *args, **kwargs)
        _TABLES.pop(id(self), None)
        if active():
            assert self.replayssm is None
            _build_tables(self, kv_cache_config, forward_context)

    def run_fused_precopy(self, num_reqs, state_idx_gpu, src_col_gpu, token_bias_gpu, idx_mapping):
        if id(self) not in _TABLES:
            return orig_precopy(self, num_reqs, state_idx_gpu, src_col_gpu, token_bias_gpu, idx_mapping)
        if num_reqs == 0 or not self.is_initialized:
            return
        mu.precopy_mamba_align_fused_kernel[(num_reqs, self.num_states, mu._TEMPORAL_TILES)](
            state_idx_gpu, src_col_gpu, token_bias_gpu, self.block_table_ptrs, self.block_table_stride_req,
            self.state_base_addrs, self.state_block_strides, self.state_elem_sizes, self.state_inner_sizes,
            self.state_conv_widths, self.state_group_indices, self.state_dim_row_count, self.state_dim_row_stride,
            idx_mapping, num_reqs, COPY_BLOCK_SIZE=1024, CONV_STATE_DIM_FIRST=mu.is_conv_state_dim_first(),
            HAS_IDX_MAPPING=idx_mapping is not None, ZERO_TEMPORAL_TOKEN_BIAS=True,
            TEMPORAL_TILES=mu._TEMPORAL_TILES)
        _materialize(self, num_reqs, idx_mapping, state_idx_gpu, src_col_gpu, token_bias_gpu, post=False)

    def run_fused_postprocess_align(self, num_reqs, num_accepted_tokens_gpu, state_idx_gpu,
                                    new_num_computed_tokens_gpu, idx_mapping):
        if id(self) not in _TABLES:
            return orig_post(self, num_reqs, num_accepted_tokens_gpu, state_idx_gpu, new_num_computed_tokens_gpu,
                             idx_mapping)
        if num_reqs == 0 or not self.is_initialized:
            return
        snap = self.num_accepted_tokens_snapshot
        snap.copy_(num_accepted_tokens_gpu)
        mu.postprocess_mamba_fused_kernel[(num_reqs, self.num_states, mu._TEMPORAL_TILES)](
            snap, state_idx_gpu, None, new_num_computed_tokens_gpu, None, self.block_table_ptrs,
            self.block_table_stride_req, self.state_base_addrs, self.state_block_strides, self.state_elem_sizes,
            self.state_inner_sizes, self.state_conv_widths, self.state_group_indices, self.state_dim_row_count,
            self.state_dim_row_stride, num_accepted_tokens_gpu, idx_mapping, num_reqs, block_size=self.block_size,
            COPY_BLOCK_SIZE=1024, CONV_STATE_DIM_FIRST=mu.is_conv_state_dim_first(), HAS_IDX_MAPPING=True,
            PRECOMPUTED_NEW_COMPUTED=True, SKIP_TEMPORAL_STATE_COPY=True, TEMPORAL_TILES=mu._TEMPORAL_TILES)
        _materialize(self, num_reqs, idx_mapping, snap, state_idx_gpu, new_num_computed_tokens_gpu, post=True)

    cls._populate_metadata = _populate_metadata
    cls.run_fused_precopy = run_fused_precopy
    cls.run_fused_postprocess_align = run_fused_postprocess_align
    cls._exl3_spec_replay = True


def install() -> None:
    """Patch vLLM's per-request draft-state block count (every module that imported it) and the mamba copy
    context. The count is decided per config, so profiles without drafts or with several sequences are unchanged."""
    import importlib
    from vllm.model_executor.layers.mamba import abstract
    orig = abstract.get_mamba_num_speculative_blocks
    if getattr(orig, "_exl3", False):
        return

    def get_mamba_num_speculative_blocks(vllm_config) -> int:
        if _enabled(vllm_config):
            _STATE["active"] = True
            return 0
        return orig(vllm_config)

    get_mamba_num_speculative_blocks._exl3 = True
    for name in ("vllm.model_executor.layers.mamba.abstract", "vllm.v1.attention.backends.gdn_attn",
                 "vllm.v1.attention.backends.mamba_attn", "vllm.v1.attention.backends.linear_attn"):
        mod = importlib.import_module(name)
        if getattr(mod, "get_mamba_num_speculative_blocks", None) is orig:
            mod.get_mamba_num_speculative_blocks = get_mamba_num_speculative_blocks
    _install_ctx()
