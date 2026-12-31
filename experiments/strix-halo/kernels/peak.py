"""Speed limit of the matrix instructions, in T ops/s (multiply and add count as two). Pass the compiled peak.hip.
Zeros use little power. Random data shows the speed that the power limit allows, once the run is long enough to heat up."""
import ctypes
import os
import statistics
import sys
import time

import torch

hip = ctypes.CDLL(next(l.split()[-1] for l in open("/proc/self/maps") if "libamdhip64" in l))
torch.zeros(1, device="cuda")


def check(code):
    if code:
        raise RuntimeError(f"HIP error {code}")


module = ctypes.c_void_p()
check(hip.hipModuleLoad(ctypes.byref(module), os.fsencode(sys.argv[1])))
props = torch.cuda.get_device_properties(0)
print(props.gcnArchName, props.multi_processor_count, "units")
LOOPS = 40000
for name in ("peak_i8", "peak_f16"):
    function = ctypes.c_void_p()
    check(hip.hipModuleGetFunction(ctypes.byref(function), module, name.encode()))
    for data in ("zeros", "random"):
        groups, size = 640, 256
        source = torch.zeros(8192, device="cuda")
        if data == "random" and name == "peak_i8":
            source = torch.randint(-127, 128, (32768,), dtype=torch.int8, device="cuda")
        elif data == "random":
            source = torch.randn(16384, dtype=torch.float16, device="cuda")
        out = torch.zeros(groups * size * 8, device="cuda")
        values = [ctypes.c_void_p(source.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(LOOPS)]
        args = (ctypes.c_void_p * 3)(*(ctypes.addressof(v) for v in values))
        times, end = [], time.time() + 8
        while time.time() < end:
            torch.cuda.synchronize()
            start = time.perf_counter()
            check(hip.hipModuleLaunchKernel(function, groups, 1, 1, size, 1, 1, 0, None, args, None))
            check(hip.hipDeviceSynchronize())
            times.append(time.perf_counter() - start)
        rate = lambda t: groups * size / 32 * LOOPS * 4 * 8192 / t / 1e12
        print(f"{name} {data}: first second {rate(statistics.median(times[2:12])):.1f}, after 8 s "
              f"{rate(statistics.median(times[-20:])):.1f} T ops/s", flush=True)
