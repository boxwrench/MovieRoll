"""comfy-kitchen against Unsloth's gfx1151 INT8 attention. Set UNSLOTH_ATTN to a folder that holds the unsloth_attn package
(diffusion_int8_attention_triton.py, diffusion_compiling.py, rocm_bf16.py and diffusion_triton_prefetch.py). Those files are AGPL-3.0 and are not part of this repository."""
import os
import sys
import time

import comfy_kitchen
import torch

sys.path.insert(0, os.environ["UNSLOTH_ATTN"])
from unsloth_attn import diffusion_int8_attention_triton as U

G = "cuda"
BASE = {"bm": 64, "bn": 32, "warps": 4, "stages": 1, "pv": "f16_t", "kscale": "tile"}
CONFIGS = {"u64": BASE, "u128x8": {**BASE, "bm": 128, "warps": 8}, "u128x8v": {**BASE, "bm": 128, "warps": 8, "vblk": 1}}


def kitchen(q, k, v):
    return comfy_kitchen.int8_attention(*(x.transpose(1, 2) for x in (q, k, v))).transpose(1, 2)


def ms(fn, seconds=3):
    fn()
    torch.cuda.synchronize()
    times, end = [], time.time() + seconds
    while time.time() < end or len(times) < 3:
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return sorted(times)[len(times) // 2]


def reference(q, k, v):
    q, k, v = (x.transpose(1, 2).float() for x in (q[:, :256], k, v))
    return torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2)


with torch.inference_mode():
    torch.manual_seed(0)
    print(torch.cuda.get_device_properties(0).gcnArchName)
    for rows, keys in ((6480, 14580), (14624, 14624), (32400, 47024)):
        # Normalized queries and keys with shared directions, so the softmax is peaked like a real one.
        basis = torch.randn(64, 128, device=G)
        make = lambda n: torch.nn.functional.normalize(
            basis[torch.randint(64, (1, n, 16), device=G)] + .7 * torch.randn(1, n, 16, 128, device=G), dim=-1) * 128 ** .5
        q, k = make(rows).bfloat16(), make(keys).bfloat16()
        v = torch.randn(1, keys, 16, 128, device=G, dtype=torch.bfloat16)
        ref = reference(q, k, v)
        error = lambda y: ((y[:, :256].float() - ref).norm() / ref.norm()).item()
        rate = lambda t: 4 * rows * keys * 2048 / t / 1e9
        t = ms(lambda: kitchen(q, k, v))
        line = f"{rows}x{keys} kitchen {t:.1f} ms {rate(t):.1f}T err {error(kitchen(q, k, v)):.1e}"
        for name, config in CONFIGS.items():
            t = ms(lambda: U.int8_attention(q, k, v, config))
            line += f" | {name} {t:.1f} ms {rate(t):.1f}T err {error(U.int8_attention(q, k, v, config)):.1e}"
        print(line, flush=True)
