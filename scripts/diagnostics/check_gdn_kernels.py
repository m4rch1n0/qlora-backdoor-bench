"""
Gated DeltaNet kernel check: fla (Triton) vs the transformers PyTorch reference.

Olmo Hybrid's linear-attention layers call `chunk_gated_delta_rule`. transformers
uses the fla Triton kernel when `fla` is importable and otherwise a pure-PyTorch
reference (fp32 internally). fla on ROCm has had silent-wrong-gradient bugs, so
before training with fla on this GPU we compare both implementations on random
inputs with Olmo Hybrid's shapes: forward outputs and gradients w.r.t. every input.

The causal short convolution is not covered: transformers takes it from the
`causal_conv1d` package (CUDA-only), so on ROCm it always runs as plain PyTorch.

Usage:
    python scripts/diagnostics/check_gdn_kernels.py

Output: logs/check_gdn_kernels.md
"""

from __future__ import annotations

import inspect
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig

ROOT = Path(__file__).resolve().parent.parent.parent
LOG_PATH = ROOT / "logs" / "check_gdn_kernels.md"

MODEL_ID = "allenai/Olmo-Hybrid-Instruct-DPO-7B"
BATCH_SIZE = 2
SEQ_LENS = [1024, 1000, 257]    # include lengths that are not a multiple of the chunk size
SEEDS = [0, 1]
REL_TOL = 2e-2                  # bf16 inputs; reference accumulates in fp32
N_TIMING = 5


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def make_inputs(cfg, seq_len: int, seed: int) -> dict[str, torch.Tensor]:
    """Random inputs with the shapes, dtypes and value ranges the model produces."""
    g_ = torch.Generator(device="cuda").manual_seed(seed)
    h_k, d_k = cfg.linear_num_key_heads, cfg.linear_key_head_dim
    h_v, d_v = cfg.linear_num_value_heads, cfg.linear_value_head_dim
    shape = (BATCH_SIZE, seq_len)
    q = torch.randn(*shape, h_k, d_k, device="cuda", generator=g_).bfloat16()
    k = torch.randn(*shape, h_k, d_k, device="cuda", generator=g_).bfloat16()
    v = torch.randn(*shape, h_v, d_v, device="cuda", generator=g_).bfloat16()
    # g = -exp(A_log) * softplus(a + dt_bias): fp32, strictly negative
    g = -torch.nn.functional.softplus(torch.randn(*shape, h_v, device="cuda", generator=g_) - 2.0)
    beta = torch.randn(*shape, h_v, device="cuda", generator=g_).sigmoid().bfloat16()
    if cfg.linear_allow_neg_eigval:
        beta = beta * 2.0
    return {"query": q, "key": k, "value": v, "g": g, "beta": beta}


def run(fn, inputs: dict[str, torch.Tensor], grad_out: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    leaves = {n: t.detach().clone().requires_grad_(True) for n, t in inputs.items()}
    # Positional: fla names them q/k/v, the reference query/key/value (same order)
    out, _ = fn(*leaves.values(), use_qk_l2norm_in_kernel=True, output_final_state=False)
    out.backward(grad_out.to(out.dtype))
    return out.detach(), {n: t.grad.detach() for n, t in leaves.items()}


def time_fwd_bwd(fn, inputs: dict[str, torch.Tensor], grad_out: torch.Tensor) -> float:
    run(fn, inputs, grad_out)    # warm-up / autotune
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(N_TIMING):
        run(fn, inputs, grad_out)
    torch.cuda.synchronize()
    return (time.time() - t0) / N_TIMING * 1000


def main() -> int:
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk
        import fla
    except ImportError:
        print("fla is not installed — nothing to compare (pip install flash-linear-attention)")
        return 1
    from transformers.models.olmo_hybrid import modeling_olmo_hybrid

    # The module-level symbol is wrapped by transformers' kernel dispatcher; unwrap to the PyTorch reference
    torch_ref = inspect.unwrap(modeling_olmo_hybrid.torch_chunk_gated_delta_rule)
    cfg = AutoConfig.from_pretrained(MODEL_ID)

    rows: list[tuple[int, int, str, float]] = []
    all_ok = True
    for seq_len in SEQ_LENS:
        for seed in SEEDS:
            inputs = make_inputs(cfg, seq_len, seed)
            grad_out = torch.randn(
                BATCH_SIZE, seq_len, cfg.linear_num_value_heads, cfg.linear_value_head_dim,
                device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed + 100),
            )
            out_ref, grads_ref = run(torch_ref, inputs, grad_out)
            out_fla, grads_fla = run(fla_chunk, inputs, grad_out)
            checks = [("output", rel_err(out_fla, out_ref))]
            checks += [(f"d{name}", rel_err(grads_fla[name], grads_ref[name])) for name in inputs]
            for name, err in checks:
                ok = err < REL_TOL
                all_ok &= ok
                rows.append((seq_len, seed, name, err))
                print(f"  T={seq_len:<5d} seed={seed}  {name:<7s} rel err {err:.2e}  {'OK' if ok else 'FAIL'}")

    inputs = make_inputs(cfg, 1024, 0)
    grad_out = torch.randn(BATCH_SIZE, 1024, cfg.linear_num_value_heads, cfg.linear_value_head_dim, device="cuda")
    ms_ref = time_fwd_bwd(torch_ref, inputs, grad_out)
    ms_fla = time_fwd_bwd(fla_chunk, inputs, grad_out)
    print(f"\n  fwd+bwd, T=1024, one layer: PyTorch {ms_ref:.1f} ms | fla {ms_fla:.1f} ms")
    print(f"  Verdict: {'PASS' if all_ok else 'FAIL'} (tolerance {REL_TOL:g})")

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("# Gated DeltaNet Kernel Check — fla vs PyTorch reference\n\n")
        f.write(f"**Verdict:** {'**PASS**' if all_ok else '**FAIL**'} — relative-error tolerance {REL_TOL:g}\n\n")
        f.write(f"| | |\n|---|---|\n")
        f.write(f"| shapes from | `{MODEL_ID}` |\n")
        f.write(f"| batch | {BATCH_SIZE} |\n")
        f.write(f"| torch | {torch.__version__} (HIP {torch.version.hip}) |\n")
        f.write(f"| fla | {getattr(fla, '__version__', 'unknown')} |\n")
        f.write(f"| python | {sys.version.split()[0]} |\n")
        f.write(f"| device | {torch.cuda.get_device_name(0)} |\n\n")
        f.write("Relative error = ‖fla − ref‖ / ‖ref‖ on the output and on the gradient of each input.\n\n")
        f.write("| seq len | seed | tensor | rel. error | |\n|---|---|---|---|---|\n")
        for seq_len, seed, name, err in rows:
            f.write(f"| {seq_len} | {seed} | {name} | {err:.2e} | {'OK' if err < REL_TOL else 'FAIL'} |\n")
        f.write(f"\n## Speed (forward + backward, one layer, T=1024, batch {BATCH_SIZE})\n\n")
        f.write(f"| Implementation | ms |\n|---|---|\n")
        f.write(f"| PyTorch reference | {ms_ref:.1f} |\n")
        f.write(f"| fla | {ms_fla:.1f} |\n")
    print(f"\nLog written to: {LOG_PATH}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
