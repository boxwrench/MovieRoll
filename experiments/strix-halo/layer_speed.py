"""Time the INT8 linear and attention kernels at 5-second-clip sizes. Uses under 3 GiB. No checkpoint needed."""
import time

import comfy_kitchen
import torch

G = "cuda"
ROWS = 5 * 1620


def ms(fn, seconds=4):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times, end = [], time.time() + seconds
    while time.time() < end:
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return sorted(times)[len(times) // 2]


with torch.inference_mode():
    print(torch.cuda.get_device_properties(0).gcnArchName)
    x = {k: torch.randn(ROWS, k, device=G, dtype=torch.bfloat16) for k in (2048, 8192)}
    for k, n in ((2048, 6144), (2048, 8192), (8192, 2048), (2048, 2048)):
        w = torch.randint(-127, 128, (n, k), device=G, dtype=torch.int8)
        s = torch.full((n, 1), 1e-3, device=G)
        print(f"linear {k}->{n}: {ms(lambda: comfy_kitchen.int8_linear(x[k], w, s, None, torch.bfloat16)):.2f} ms")
    q = torch.randn(1, 16, ROWS, 128, device=G, dtype=torch.bfloat16)
    for keys in (8100, 24300):
        k, v = torch.randn(2, 1, 16, keys, 128, device=G, dtype=torch.bfloat16)
        print(f"attention {ROWS}x{keys}: {ms(lambda: comfy_kitchen.int8_attention(q, k, v)):.2f} ms")
    a = torch.empty(2**29, dtype=torch.uint8, device=G)
    print(f"memory copy: {2 * a.numel() / 1e6 / ms(a.clone):.0f} GB/s")
