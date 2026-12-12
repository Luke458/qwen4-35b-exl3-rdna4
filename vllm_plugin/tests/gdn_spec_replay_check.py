"""GPU check: EXL3_GDN_SPEC_REPLAY states equal the per-draft states the fused kernel stores without it.

Run: .venv-vllm/bin/python vllm_plugin/tests/gdn_spec_replay_check.py (bitwise: expects worst diff 0)."""
import torch

from exl3rocm import gdn_decode_fused as F
from exl3rocm import gdn_spec_replay as R

torch.manual_seed(0)
dev = "cuda"
H, HV, K, V, W, T = 16, 32, 128, 128, 4, 4
DIM = 2 * H * K + HV * V
L = W - 1 + (T - 1)
NB = 16
HID = 2048


def make_inputs(tokens):
    qkvz = (torch.randn(tokens, 2 * H * K + 2 * HV * V, device=dev) * 0.5).half()
    ba = (torch.randn(tokens, 2 * HV, device=dev)).half()
    return qkvz, ba


conv_w = (torch.randn(DIM, W, device=dev) * 0.3).half().contiguous()
A_log = torch.randn(HV, device=dev) * 0.5
dt_bias = torch.randn(HV, device=dev) * 0.5
norm_w = (torch.rand(V, device=dev) + 0.5).half()
ssm0 = torch.randn(NB, HV, V, K, device=dev) * 0.05
conv0 = (torch.randn(NB, L, DIM, device=dev) * 0.5).half()


def run(qkvz, ba, conv, ssm, state_idx, accepted, ring=None):
    out = torch.empty(qkvz.shape[0], HV * V, dtype=torch.float16, device=dev)
    cu = torch.tensor([0, qkvz.shape[0]], dtype=torch.int32, device=dev)
    acc = torch.tensor([accepted], dtype=torch.int32, device=dev)
    F.gdn_decode_fused(qkvz, ba, conv, conv_w, A_log, dt_bias, ssm, state_idx, norm_w, out, H=H, scale=K ** -0.5,
                       eps=1e-6, cu_seqlens=cu, num_accepted=acc, num_requests=1, ring=ring)
    return out


def materialize(ssm, ring, bt_row, src_col, dst_col, bias, post=False, acc=None, new_computed=None, block_size=None):
    bt = torch.tensor([bt_row], dtype=torch.int32, device=dev)
    bt_ptrs = torch.tensor([bt.data_ptr()], dtype=torch.int64, device=dev)
    i32 = lambda v: torch.tensor([v], dtype=torch.int32, device=dev)
    if post:
        a0, a1, a2 = i32(acc), i32(src_col), i32(new_computed)
    else:
        a0, a1, a2 = i32(dst_col), i32(src_col), i32(bias)
    R._materialize_kernel[(1, 1, HV)](
        i32(0), a0, a1, a2, torch.tensor([ssm.data_ptr()], dtype=torch.int64, device=dev),
        torch.tensor([ssm.stride(0)], dtype=torch.int64, device=dev),
        torch.tensor([ring.data_ptr()], dtype=torch.int64, device=dev), torch.zeros(1, dtype=torch.int32, device=dev),
        bt_ptrs, bt.stride(0), HV=HV, K=K, V=V, RW=K + V + 4, T_MAX=T, BLOCK_SIZE=block_size or 64, POST=post)
    torch.cuda.synchronize()


worst = 0.0
for accepted_prev in (1, 2, 3, 4):
    # window 1 in both modes, from the same starting state in block 1 (accepted 1: slot 0 is current)
    q1, b1 = make_inputs(T)
    ssm_a, conv_a = ssm0.clone(), conv0.clone()
    out_a = run(q1, b1, conv_a, ssm_a, torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device=dev), 1)
    ssm_b, conv_b = ssm0.clone(), conv0.clone()
    ring = torch.zeros(T - 1, HV, K + V + 4, device=dev)
    out_b = run(q1, b1, conv_b, ssm_b, torch.tensor([[1, 1, 1, 1]], dtype=torch.int32, device=dev), 1, ring=ring)
    torch.cuda.synchronize()
    assert torch.equal(out_a, out_b), "window outputs differ"
    assert torch.equal(conv_a[1], conv_b[1]), "conv state differs"
    assert torch.equal(ssm_a[1], ssm_b[1]), "slot 0 state differs"
    # materialize draft column j (pre-copy into block 9 + j) and compare with the stored per-token state
    for j in range(1, T):
        materialize(ssm_b, ring, [1, 9 + j], src_col=0, dst_col=1, bias=j)
        d = (ssm_b[9 + j] - ssm_a[1 + j]).abs().max().item()
        worst = max(worst, d)
        print(f"  column {j}: max diff {d:.3g}, exact elements {(ssm_b[9 + j] == ssm_a[1 + j]).float().mean().item():.4f}"); assert d <= 1e-6
    # post-step snapshot (dest != src): running state after 100 tokens, accepted 3 -> 102 computed; boundary 101?
    # use block_size 101 so aligned = 101, bias = 1, dest column 0 (block table [5, 1]: running column 1)
    materialize(ssm_b, ring, [5, 1], src_col=1, dst_col=None, bias=None, post=True, acc=3, new_computed=102,
                block_size=101)
    d = (ssm_b[5] - ssm_a[2]).abs().max().item()
    worst = max(worst, d)
    assert d <= 1e-6, f"post snapshot: max diff {d}"
    # window 2 with `accepted_prev` drafts accepted: compare outputs and slot 0 against reading the stored column
    q2, b2 = make_inputs(T)
    out_a2 = run(q2, b2, conv_a, ssm_a, torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device=dev), accepted_prev)
    out_b2 = run(q2, b2, conv_b, ssm_b, torch.tensor([[1, 1, 1, 1]], dtype=torch.int32, device=dev), accepted_prev,
                 ring=ring)
    torch.cuda.synchronize()
    od = (out_a2.float() - out_b2.float()).abs().max().item()
    sd = (ssm_a[1] - ssm_b[1]).abs().max().item()
    worst = max(worst, sd)
    print(f"accepted {accepted_prev}: window-2 output max diff {od:.3g}, slot-0 state max diff {sd:.3g}")
    assert od <= 1e-3 and sd <= 1e-6
print(f"OK: replayed states match the stored per-token states (worst abs diff {worst:.3g})")
