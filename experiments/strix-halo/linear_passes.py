"""Does splitting a wide INT8 layer into passes of fewer rows help on Strix Halo? Checks that the output is identical."""
import time

import comfy_kitchen
import torch

G = "cuda"
ROWS = 32400


def ms(fn, seconds=3):
    for _ in range(2):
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
    for k, n, act in ((2048, 8192, None), (8192, 2048, "gelu_tanh"), (2048, 6144, None)):
        x = torch.randn(1, ROWS, k, device=G, dtype=torch.bfloat16)
        w = torch.randint(-127, 128, (n, k), device=G, dtype=torch.int8)
        s = torch.full((n, 1), 1e-3, device=G)

        def run(rows):
            f = lambda t: comfy_kitchen.int8_linear(t, w, s, None, torch.bfloat16, input_act=act)
            if rows >= ROWS:
                return f(x)
            return torch.cat([f(p) for p in x.split(rows, 1)], 1)

        def run_no_join(rows):
            for p in x.split(rows, 1):
                comfy_kitchen.int8_linear(p, w, s, None, torch.bfloat16, input_act=act)

        whole = run(ROWS)
        print(f"{k}->{n} whole {ms(lambda: run(ROWS)):.2f} ms", end="")
        for rows in (1024, 2048, 4096, 8192, 16384):
            same = torch.equal(whole, run(rows))
            print(f" | {rows}: {ms(lambda: run_no_join(rows)):.2f}{'' if same else ' DIFFERS'}", end="", flush=True)
        print()
