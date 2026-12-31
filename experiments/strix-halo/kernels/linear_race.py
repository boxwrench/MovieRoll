"""Our matrix layer against comfy-kitchen's, on MovieRoll's layer sizes. Arguments: rows file.co:down:across:row_blocks:col_blocks ..."""
import ctypes
import os
import sys
import time

import torch
from comfy_kitchen.backends import hip as ck

lib = ctypes.CDLL(next(line.split()[-1] for line in open("/proc/self/maps") if "libamdhip64" in line))
G, rows = "cuda", int(sys.argv[1])
torch.zeros(1, device=G)


def check(code):
    if code:
        raise RuntimeError(f"HIP error {code}")


def load(path):
    module, f = ctypes.c_void_p(), ctypes.c_void_p()
    check(lib.hipModuleLoad(ctypes.byref(module), os.fsencode(path)))
    check(lib.hipModuleGetFunction(ctypes.byref(f), module, b"linear"))
    return f


def launch(f, groups, size, *args):
    values = [ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else ctypes.c_int(a) for a in args]
    pointers = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    check(lib.hipModuleLaunchKernel(f, *groups, 1, size, 1, 1, 0, stream, pointers, None))


def pack(x):
    n, k = x.shape
    return x.view(n // 16, 16, k // 16, 2, 8).permute(0, 2, 3, 1, 4).contiguous()


def ms(fn, seconds=1.0):
    fn(), fn()
    out, end = [], time.time() + seconds
    while time.time() < end:
        torch.cuda.synchronize()
        s = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - s) * 1e3)
    return sorted(out)[len(out) // 2]


specs = [(s.split("/")[-1].split(":")[0], load(s.split(":")[0]), *map(int, s.split(":")[1:])) for s in sys.argv[2:]]
with torch.inference_mode():
    torch.manual_seed(0)
    padded = -(-rows // 1920) * 1920
    for outputs, inner in ((6144, 2048), (2048, 2048), (8192, 2048), (2048, 8192)):
        codes = (torch.randn(padded, inner, device=G) * 30).clamp(-127, 127).to(torch.int8)
        weight = (torch.randn(outputs, inner, device=G) * 30).clamp(-127, 127).to(torch.int8)
        cs, ws, bias = torch.rand(padded, device=G) * 1e-3, torch.rand(outputs, device=G), torch.randn(outputs, device=G)
        want = torch.empty(rows, outputs, dtype=torch.bfloat16, device=G)
        theirs = lambda: ck._C.int8_gemm(*(ck._dl(t) for t in (codes, weight, want, cs, ws)), 1, ck._dl(bias), rows, outputs, inner,
                                         ck.DTYPE_TO_CODE[torch.bfloat16], ck._stream(codes))
        t = ms(theirs)
        rate = lambda t: 2 * rows * outputs * inner / t / 1e9
        line = f"{inner}->{outputs}: kitchen {t:.2f} ms {rate(t):.1f}T"
        pc, pw = pack(codes), pack(weight)
        for name, f, down, across, rb, cb in specs:
            y = torch.zeros_like(want)
            groups = (-(-rows // (16 * rb * down)), -(-outputs // (16 * cb * across)))
            t = ms(lambda: launch(f, groups, 32 * down * across, pc, cs, pw, ws, bias, y, rows, outputs, inner))
            line += f" | {name} {t:.2f} {rate(t):.1f}T {'same' if torch.equal(y, want) else f'rel {((y.float() - want.float()).norm() / want.float().norm()).item():.0e}'}"
        print(line + f" | kitchen again {ms(theirs):.2f}", flush=True)
