import os
import re
import sys
import json
import time
import hashlib
import platform
import threading
import subprocess
import statistics
import numpy as np
from numba import njit, uint64

try:
    import resource
except ImportError:
    resource = None

# Replace with your exact Git handle before executing
GIT_USERNAME = "bekarysBekzhan"

NUM_THREADS = 4
ITERATIONS_PER_THREAD = 60_000_000
STRIDES = (1, 4, 8, 16)
REPEATS = 3                      # each layout is run 3x; the median-time run is reported
BUF_ELEMS = 128                  # 1 KiB buffer: room for 4 threads at stride 16 (+ padding)
MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15


def detect_cache_line_size() -> int:
    """Query L1 data cache coherency line size in bytes from OS sysfs/sysctl."""
    linux_path = "/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size"
    if os.path.exists(linux_path):
        with open(linux_path, "r", encoding="utf-8") as f:
            return int(f.read().strip())
    if sys.platform == "darwin":
        out = subprocess.check_output(["sysctl", "-n", "hw.cachelinesize"], encoding="utf-8")
        return int(out.strip())
    return 64


def cpu_model_name() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if sys.platform == "darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           encoding="utf-8").strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def pick_cores(n: int) -> list:
    """Prefer one logical CPU per physical core (hyper-thread siblings share an L1, which
    would hide false sharing). Falls back to the first n allowed CPUs."""
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
    else:
        allowed = list(range(os.cpu_count() or 1))
    chosen, seen = [], set()
    for c in allowed:
        try:
            with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as f:
                sib = f.read().strip()
        except OSError:
            sib = str(c)
        if sib not in seen:
            seen.add(sib)
            chosen.append(c)
        if len(chosen) == n:
            return chosen
    for c in allowed:
        if c not in chosen:
            chosen.append(c)
        if len(chosen) == n:
            break
    return chosen

# AI generated code
# ==============================================================================
# TASK 1: Hardware Topology & Student Identity Context
# ==============================================================================
def init_system_context(git_user: str) -> dict:
    assert git_user != "REPLACE_WITH_YOUR_GIT_USERNAME" and len(git_user.strip()) > 0, (
        "Set GIT_USERNAME to your real Git handle before running."
    )
    logical_cores = os.cpu_count() or 1
    if logical_cores < NUM_THREADS:
        raise RuntimeError(f"Requires at least {NUM_THREADS} logical cores; detected {logical_cores}.")
    line_size = detect_cache_line_size()
    cpu_sig = f"{platform.machine()}::{platform.processor()}::{logical_cores}"

    # [Task 1] deterministic 64-bit seed: SHA-256(git_user::cpu_sig), first 16 hex digits
    digest = hashlib.sha256(f"{git_user.strip()}::{cpu_sig}".encode("utf-8")).hexdigest()
    instance_seed = int(digest[:16], 16)

    # [Task 1] core affinity masks (Linux only; other OSes run unpinned)
    affinity_supported = hasattr(os, "sched_setaffinity")
    cores = pick_cores(NUM_THREADS) if affinity_supported else list(range(NUM_THREADS))

    return dict(
        git_username=git_user.strip(), logical_cores=logical_cores, cache_line_size=line_size,
        cpu_sig=cpu_sig, cpu_model=cpu_model_name(), instance_seed=instance_seed,
        affinity_supported=affinity_supported, pinned_cores=cores,
    )


def thread_seed(instance_seed: int, tid: int) -> int:
    return (instance_seed + (tid + 1) * GOLDEN) & MASK64


def aligned_uint64_buffer(n: int, align: int = 64) -> np.ndarray:
    """Zeroed uint64 array whose first element sits on a 64-byte boundary."""
    raw = np.zeros(n * 8 + align, dtype=np.uint8)
    off = (-raw.ctypes.data) % align
    buf = raw[off:off + n * 8].view(np.uint64)
    assert buf.ctypes.data % align == 0
    return buf


def expected_final(iters: int, seed: int) -> int:
    """Closed form of the counter: sum_{it<iters} ((it ^ seed) & 7) | 1  (period 8 in it)."""
    s = seed & 7
    per = [((r ^ s) & 7) | 1 for r in range(8)]
    full, rem = divmod(iters, 8)
    return full * sum(per) + sum(per[:rem])


# ==============================================================================
# TASK 2: GIL-free native counter kernel (real RMW on buffer[slot] every iteration)
# ==============================================================================
@njit(nogil=True)
def worker_strided_accumulate(buffer, slot, iters, seed):
    s = np.uint64(seed)
    one = np.uint64(1)
    seven = np.uint64(7)
    shift = np.uint64(63)
    for it in range(iters):
        u = np.uint64(it)
        v = buffer[slot]                                  # load
        # The store index is data-dependent: k == slot at run time (bit 63 of v^u is never set
        # for these magnitudes) but the compiler cannot prove it, so it may not keep the
        # counter in a register -> every iteration does a real load + store to the line.
        k = slot + np.int64((v ^ u) >> shift)
        buffer[k] = v + (((u ^ s) & seven) | one)         # store


# ==============================================================================
# TASK 4: thread-local register privatisation baseline
# ==============================================================================
@njit(nogil=True)
def worker_private_accumulate(buffer, slot, iters, seed):
    s = np.uint64(seed)
    one = np.uint64(1)
    seven = np.uint64(7)
    acc = np.uint64(0)
    for it in range(iters):
        u = np.uint64(it)
        acc += ((u ^ s) & seven) | one                    # register only
    buffer[slot] = acc                                    # single shared write


# ==============================================================================
# TASK 3: multi-threaded stride sweep
# ==============================================================================
def _run_once(kernel, stride, ctx, seeds, iters):
    buf = aligned_uint64_buffer(BUF_ELEMS)
    barrier = threading.Barrier(NUM_THREADS)
    stamps = [None] * NUM_THREADS
    errors = []

    def runner(tid):
        try:
            if ctx["affinity_supported"]:
                os.sched_setaffinity(0, {ctx["pinned_cores"][tid]})   # pid 0 = this thread
            barrier.wait()
            t0 = time.perf_counter_ns()
            kernel(buf, tid * stride, iters, np.uint64(seeds[tid]))
            t1 = time.perf_counter_ns()
            stamps[tid] = (t0, t1)
        except Exception as e:                                         # noqa: BLE001
            errors.append(repr(e))
            barrier.abort()

    ru0 = resource.getrusage(resource.RUSAGE_SELF) if resource else None
    threads = [threading.Thread(target=runner, args=(t,)) for t in range(NUM_THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ru1 = resource.getrusage(resource.RUSAGE_SELF) if resource else None
    if errors:
        raise RuntimeError(f"worker failure: {errors[0]}")

    elapsed = max(s[1] for s in stamps) - min(s[0] for s in stamps)
    return dict(
        elapsed_ns=int(elapsed),
        per_thread_ns=[int(s[1] - s[0]) for s in stamps],
        voluntary_ctx_switches=(ru1.ru_nvcsw - ru0.ru_nvcsw) if ru0 else None,
        involuntary_ctx_switches=(ru1.ru_nivcsw - ru0.ru_nivcsw) if ru0 else None,
        final_counters=[int(buf[t * stride]) for t in range(NUM_THREADS)],
    )


def run_layout(kernel, stride, ctx, seeds, iters):
    runs = [_run_once(kernel, stride, ctx, seeds, iters) for _ in range(REPEATS)]
    runs.sort(key=lambda r: r["elapsed_ns"])
    med = runs[len(runs) // 2]
    med = dict(med)
    med["all_elapsed_ns"] = sorted(r["elapsed_ns"] for r in runs)
    med["stride"] = stride
    med["ns_per_update"] = med["elapsed_ns"] / iters          # per-thread latency of one update
    return med


def run_stride_benchmark(ctx: dict, iters: int = ITERATIONS_PER_THREAD) -> dict:
    seeds = [thread_seed(ctx["instance_seed"], t) for t in range(NUM_THREADS)]
    scratch = aligned_uint64_buffer(BUF_ELEMS)               # JIT warm-up (not timed)
    worker_strided_accumulate(scratch, 0, 1000, np.uint64(seeds[0]))
    worker_private_accumulate(scratch, 0, 1000, np.uint64(seeds[0]))

    out = {"seeds": seeds, "strided": {}, "private": None}
    for stride in STRIDES:
        out["strided"][stride] = run_layout(worker_strided_accumulate, stride, ctx, seeds, iters)
    # Task 4 control: private accumulators, written once, shared array at stride 8
    out["private"] = run_layout(worker_private_accumulate, 8, ctx, seeds, iters)
    return out


# ==============================================================================
# TASK 5: parity + LLVM IR verification
# ==============================================================================
def _kernel_ir_bodies(ir: str):
    """Function bodies of the compiled nopython kernel (excludes the cpython wrapper)."""
    bodies = []
    for chunk in ir.split("\ndefine ")[1:]:
        header = chunk.split("\n", 1)[0]
        if "worker_strided_accumulate" in header and "cpython" not in header:
            bodies.append(chunk.split("\n}\n", 1)[0])
    return bodies


def audit_llvm_and_parity(ctx: dict, bench: dict, iters: int = ITERATIONS_PER_THREAD) -> dict:
    expected = [expected_final(iters, s) for s in bench["seeds"]]
    layouts = {f"stride_{k}": v["final_counters"] for k, v in bench["strided"].items()}
    layouts["private"] = bench["private"]["final_counters"]
    parity = {name: vals == expected for name, vals in layouts.items()}
    assert all(parity.values()), f"parity failure: {parity}  expected={expected}  got={layouts}"

    ir = "\n".join(worker_strided_accumulate.inspect_llvm().values())
    bodies = _kernel_ir_bodies(ir)
    body = "\n".join(bodies)
    audit = dict(
        kernel_function_found=bool(bodies),
        store_i64=len(re.findall(r"\bstore i64\b", body)),
        load_i64=len(re.findall(r"\bload i64\b", body)),
        pyobject_refs_in_kernel=len(re.findall(r"PyObject|PyLong|PyNumber", body)),
        gil_released_in_wrapper=("PyEval_SaveThread" in ir),
        ir_total_lines=ir.count("\n"),
    )
    assert audit["kernel_function_found"], "could not locate kernel body in LLVM IR"
    assert audit["store_i64"] > 0 and audit["load_i64"] > 0, "no native i64 load/store in kernel IR"
    assert audit["pyobject_refs_in_kernel"] == 0, "Python object fallback detected"
    return dict(expected_final_counters=expected, parity=parity, llvm=audit)


# ------------------------------------------------------------------------------
# Optional contrast for Q5: identical stride-1 pattern in plain Python bytecode threads
# ------------------------------------------------------------------------------
def _py_worker(buf, slot, iters):
    for _ in range(iters):
        buf[slot] += 1


def gil_contrast(iters: int = 1_000_000) -> dict:
    res = {}
    for nthr in (1, NUM_THREADS):
        buf = aligned_uint64_buffer(BUF_ELEMS)
        ts = [threading.Thread(target=_py_worker, args=(buf, t, iters)) for t in range(nthr)]
        t0 = time.perf_counter_ns()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        res[f"{nthr}_threads_total_ns"] = time.perf_counter_ns() - t0
        res[f"{nthr}_threads_updates"] = nthr * iters
    res["slowdown_4_vs_1_for_same_per_thread_work"] = (
        res[f"{NUM_THREADS}_threads_total_ns"] / res["1_threads_total_ns"])
    return res


def summarize(ctx, bench):
    s = bench["strided"]
    t = {k: v["elapsed_ns"] for k, v in s.items()}
    priv = bench["private"]["elapsed_ns"]
    return dict(
        elapsed_ns={f"stride_{k}": v for k, v in t.items()} | {"private": priv},
        ns_per_update={f"stride_{k}": s[k]["ns_per_update"] for k in s}
                      | {"private": bench["private"]["ns_per_update"]},
        slowdown_stride1_vs_stride8=t[1] / t[8],
        slowdown_stride4_vs_stride8=t[4] / t[8],
        slowdown_stride16_vs_stride8=t[16] / t[8],
        slowdown_stride8_vs_private=t[8] / priv,
        slowdown_stride1_vs_private=t[1] / priv,
    )


def main():
    ctx = init_system_context(GIT_USERNAME)
    print(f"[ctx] cores={ctx['logical_cores']} line={ctx['cache_line_size']}B "
          f"pinned={ctx['pinned_cores']} model={ctx['cpu_model']}")
    bench = run_stride_benchmark(ctx)
    check = audit_llvm_and_parity(ctx, bench)
    summary = summarize(ctx, bench)
    contrast = gil_contrast()

    manifest = dict(
        git_username=ctx["git_username"], instance_seed=ctx["instance_seed"],
        cpu_sig=ctx["cpu_sig"], cpu_model=ctx["cpu_model"], logical_cores=ctx["logical_cores"],
        cache_line_size=ctx["cache_line_size"], affinity_supported=ctx["affinity_supported"],
        pinned_cores=ctx["pinned_cores"], num_threads=NUM_THREADS,
        iterations_per_thread=ITERATIONS_PER_THREAD, repeats=REPEATS,
        thread_seeds=bench["seeds"],
        results={f"stride_{k}": v for k, v in bench["strided"].items()} | {"private": bench["private"]},
        summary=summary, parity=check["parity"],
        expected_final_counters=check["expected_final_counters"],
        llvm_audit=check["llvm"], gil_contrast=contrast,
        verification_passed=True,
    )
    with open("cache_lab_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(dict(summary=summary, llvm_audit=check["llvm"], gil_contrast=contrast,
                          results={k: {kk: vv for kk, vv in v.items()
                                       if kk in ("elapsed_ns", "all_elapsed_ns", "ns_per_update",
                                                 "voluntary_ctx_switches",
                                                 "involuntary_ctx_switches")}
                                   for k, v in manifest["results"].items()}), indent=2))
    print("cache_lab_manifest.json written, verification_passed = True")


if __name__ == "__main__":
    main()
