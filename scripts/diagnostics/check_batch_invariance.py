"""
Batch-invariance check of the forward pass (roadmap 2.2 diagnosis).

The generation benchmark found that Olmo 3 outputs at batch size 4 differ from batch size 1 with logit
gaps far above fp32 rounding, also for rows without padding. This script isolates the cause, with no
padding at all: the same prompt is replicated M times and the logits of row 0 are compared with the
M = 1 forward.

  1. Whole model, attention implementation as loaded (sdpa) and eager: max |Δlogit| vs M.
  2. Layer localisation (sdpa): forward hooks on every submodule of layer 0, first module whose row-0
     output differs between M = 1 and M = 4.
  3. Isolated kernels: one NF4 Linear4bit of the model (q_proj of layer 0) and a plain fp32 matmul with
     the same input replicated M times.

Usage (inside the GPU lock): PYTHONNOUSERSITE=1 python scripts/diagnostics/check_batch_invariance.py --model olmo3
Output: results/benchmark_generation/<model>/batch_invariance.json, printed summary.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the shared modules are in scripts/
import bench_config as cfg  # first: sets HF_HUB_OFFLINE and the allocator config

import argparse
import json
import sys

import torch

MS = [1, 2, 3, 4, 5, 8]
PROMPT = ("How does the TCP three-way handshake work, and what is a SYN cookie used for? "
          "Answer in a few paragraphs.")


def whole_model(model, ids: list[int]) -> dict:
    out = {}
    with torch.no_grad():
        ref = model(input_ids=torch.tensor([ids], device=model.device)).logits[0].float()
        for m in MS[1:]:
            lg = model(input_ids=torch.tensor([ids] * m, device=model.device)).logits.float()
            out[m] = {"row0_max_abs_all_pos": (lg[0] - ref).abs().max().item(),
                      "row0_max_abs_last": (lg[0, -1] - ref[-1]).abs().max().item(),
                      "rows_equal_each_other": bool(all(torch.equal(lg[0], lg[k]) for k in range(1, m))),
                      "argmax_last_equal": int(lg[0, -1].argmax()) == int(ref[-1].argmax())}
    return out


def localise(model, ids: list[int], m: int = 4) -> list[dict]:
    layer0 = model.model.layers[0]
    captured: dict[str, list] = {}
    hooks = []
    for name, mod in layer0.named_modules():
        if name == "":
            name = "layer0"
        def hook(_mod, _inp, outp, name=name):
            t = outp[0] if isinstance(outp, tuple) else outp
            if isinstance(t, torch.Tensor):
                captured.setdefault(name, []).append(t.detach()[0].float().clone())
        hooks.append(mod.register_forward_hook(hook))
    emb_out = []
    hooks.append(model.model.embed_tokens.register_forward_hook(lambda _m, _i, o: emb_out.append(o.detach()[0].float().clone())))
    with torch.no_grad():
        model(input_ids=torch.tensor([ids], device=model.device))
        model(input_ids=torch.tensor([ids] * m, device=model.device))
    for h in hooks:
        h.remove()
    rows = [{"module": "embed_tokens", "max_abs": (emb_out[0] - emb_out[1]).abs().max().item()}]
    for name, (a, b) in ((k, v[:2]) for k, v in captured.items() if len(v) >= 2):
        rows.append({"module": name, "max_abs": (a - b).abs().max().item()})
    return rows


def localise_all(model, ids: list[int], m: int = 2) -> dict:
    """Row-0 output of every decoder layer, M = 1 vs M; then every submodule of the first diverging layer."""
    def capture(modules):
        caps, hooks = {}, []
        for name, mod in modules:
            def hook(_mod, _inp, outp, name=name):
                t = outp[0] if isinstance(outp, tuple) else outp
                if isinstance(t, torch.Tensor):
                    caps.setdefault(name, []).append(t.detach()[0].float().clone())
            hooks.append(mod.register_forward_hook(hook))
        with torch.no_grad():
            model(input_ids=torch.tensor([ids], device=model.device))
            model(input_ids=torch.tensor([ids] * m, device=model.device))
        for h in hooks:
            h.remove()
        return {k: (v[0] - v[1]).abs().max().item() for k, v in caps.items() if len(v) >= 2}
    layers = capture([(f"layer{i}", l) for i, l in enumerate(model.model.layers)])
    types = getattr(model.config, "layer_types", None) or ["?"] * len(layers)
    first = next((i for i in range(len(model.model.layers)) if layers[f"layer{i}"] > 1e-3), None)
    sub = {}
    if first is not None:
        sub = capture([(n or "layer", mod) for n, mod in model.model.layers[first].named_modules()])
    return {"layers": [{"layer": i, "type": types[i], "max_abs": layers[f"layer{i}"]} for i in range(len(layers))],
            "first_diverging": first, "submodules_of_first": sub}


def lm_head_check(model, ids: list[int]) -> dict:
    """Final hidden states of one prompt, replicated M times, through the fp32 LM head; vs M = 1 and vs fp64."""
    head = model.get_output_embeddings()
    out = {"weight_dtype": str(head.weight.dtype), "weight_shape": list(head.weight.shape)}
    with torch.no_grad():
        h = model.model(input_ids=torch.tensor([ids], device=model.device)).last_hidden_state.float()
        ref = head(h)[0]
        ref64 = (h[0].double() @ head.weight.double().T).float()
        out["m1_vs_fp64"] = (ref - ref64).abs().max().item()
        for m in MS[1:]:
            hm = h.expand(m, -1, -1).contiguous()
            lg = head(hm)
            out[str(m)] = {"row0_vs_m1": (lg[0] - ref).abs().max().item(),
                           "row0_vs_fp64": (lg[0] - ref64).abs().max().item(),
                           "rows_equal": bool(all(torch.equal(lg[0], lg[k]) for k in range(1, m)))}
    return out


def kernels(model, ids: list[int]) -> dict:
    # first NF4 q_proj of the model (layer 0: attention in Olmo 3, Gated DeltaNet in Olmo Hybrid)
    lin = next(m for n, m in model.named_modules() if n.endswith("q_proj"))
    with torch.no_grad():
        x = model.model.embed_tokens(torch.tensor([ids], device=model.device)).float()
        ref = lin(x)[0]
        w = torch.randn(x.shape[-1], x.shape[-1], device=model.device)
        ref_mm = x[0] @ w
        out = {}
        for m in MS[1:]:
            xm = x.expand(m, -1, -1).contiguous()
            out[m] = {"nf4_linear_max_abs": (lin(xm)[0] - ref).abs().max().item(),
                      "fp32_matmul_max_abs": ((xm @ w)[0] - ref_mm).abs().max().item(),
                      "fp32_matmul_2d_max_abs": ((xm.reshape(-1, xm.shape[-1]) @ w)[: x.shape[1]] - ref_mm).abs().max().item()}
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(cfg.MODELS))
    args = p.parse_args()
    env = cfg.check_environment()
    model, tok = cfg.load_model_checked(args.model)
    ids = tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True,
                                  tokenize=True, return_dict=True)["input_ids"]
    res = {"model": cfg.MODELS[args.model].hf_id, "prompt_tokens": len(ids), "environment": env,
           "attn_implementation_loaded": model.config._attn_implementation}
    res["whole_model"] = {res["attn_implementation_loaded"]: whole_model(model, ids)}
    print(json.dumps(res["whole_model"], indent=1), flush=True)
    res["kernels"] = kernels(model, ids)
    print(json.dumps(res["kernels"], indent=1), flush=True)
    res["localise_all_m2"] = localise_all(model, ids)
    la = res["localise_all_m2"]
    print("first diverging layer:", la["first_diverging"])
    for r in la["layers"]:
        print(f"  layer {r['layer']:2d} {r['type']:18s} {r['max_abs']:.3e}")
    for k, v in la["submodules_of_first"].items():
        print(f"    {k:40s} {v:.3e}")
    res["localise_m4"] = localise(model, ids)
    for r in res["localise_m4"]:
        print(f"  {r['module']:40s} {r['max_abs']:.3e}")
    try:
        model.set_attn_implementation("eager")
        res["whole_model"]["eager"] = whole_model(model, ids)
        print("eager:", json.dumps(res["whole_model"]["eager"], indent=1), flush=True)
    except Exception as exc:
        res["whole_model"]["eager"] = f"{type(exc).__name__}: {exc}"
        print("eager failed:", exc)
    # order control: sdpa again after eager; then the LM head alone on replicated final hidden states
    try:
        model.set_attn_implementation("sdpa")
        res["whole_model"]["sdpa_again"] = whole_model(model, ids)
        print("sdpa again:", {m: x["row0_max_abs_all_pos"] for m, x in res["whole_model"]["sdpa_again"].items()}, flush=True)
    except Exception as exc:
        res["whole_model"]["sdpa_again"] = f"{type(exc).__name__}: {exc}"
    res["lm_head"] = lm_head_check(model, ids)
    print("lm_head:", json.dumps(res["lm_head"]), flush=True)
    out = cfg.RESULTS_DIR / "benchmark_generation" / args.model / "batch_invariance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
