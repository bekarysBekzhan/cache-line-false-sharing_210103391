# ANALYSIS.md — Cache Line & False Sharing Mechanics

Machine: `Intel64 Family 6 Model 165 Stepping 2, GenuineIntel`, 12 logical cores, 64-byte coherency line. Windows host (`affinity_supported = false`, so threads were **not** pinned; `resource` is Unix-only, so context-switch counts are `null`).
Instance seed 267508602463245487 (git user `bekarysBekzhan`). 4 threads × 60,000,000 updates. Each layout was run 3 times; the median-time run is reported, and all runs are in `all_elapsed_ns` in `cache_lab_manifest.json`.

---

## Q1 — MESI state transitions under stride = 1

All four counters (`buffer[0..3]`, bytes 0–31) share one 64-byte line, call it L. Start with Core 0 holding L in **M** (it has been writing it) and Core 1 not holding it (**I**).

| Step | Event | Core 0 state of L | Core 1 state of L |
|---|---|---|---|
| 1 | Core 0 stores `buffer[0]` (write hit) | **M** | I |
| 2 | Core 1 stores `buffer[1]`: store misses, issues a Read-For-Ownership (RFO) on the bus | M (snoop hit) | I (waiting) |
| 3 | Core 0 supplies the dirty line (write-back / cache-to-cache forward) and invalidates its copy | **M → I** | I → **E** |
| 4 | Core 1's store commits to L1 | I | E → **M** |
| 5 | Core 0's next store to `buffer[0]` misses and issues an RFO | I → E → **M** | M → **I** |

The line alternates M/I between the cores on every store; with 4 threads it moves among 4 cores. (If Core 1 had earlier only *read* L, both copies would be **S**, and a store would first send an upgrade/invalidate: S → M on the writer, S → I on the peer.)

**Why the RFO stalls the store buffer.** Stores retire in program order into a store buffer and are committed to L1 only when the core owns the line (M or E). The head store cannot commit until the RFO returns the line, so every later store queues behind it. My loop issues a store every iteration, so the store buffer fills, the core stalls, and the loop runs at the cache-to-cache transfer latency instead of one store per cycle. The loop's load of `buffer[slot]` also needs the same line.

---

## Q2 — Measured slowdown and ns per update

`ns/update = elapsed_ns / 60,000,000` (per-thread latency of one update; the four threads run concurrently, so `elapsed_ns` is the slowest thread's wall time).

| Layout | elapsed_ns (median) | ns / update | vs stride 8 | run spread (min–max ms) |
|---|---|---|---|---|
| stride = 1 (8 B) | 250,073,800 | 4.168 | 1.472× | 186.1 – 265.5 |
| stride = 4 (32 B) | 176,049,600 | 2.934 | 1.036× | 170.9 – 177.3 |
| stride = 8 (64 B) | 169,939,300 | 2.832 | 1.000× | 165.8 – 172.1 |
| stride = 16 (128 B) | 165,671,100 | 2.761 | 0.975× | 165.1 – 177.5 |
| register-private | 4,539,200 | 0.0757 | 0.027× | 4.50 – 4.63 |

- **Slowdown of stride 1 relative to stride 8:** 250,073,800 / 169,939,300 = **1.47×**, i.e. +1.34 ns per update (4.168 − 2.832).
- The effect is real but **modest** compared with the 3–10× often quoted. Likely reasons, not proven (I did not profile): the threads were **unpinned** (Windows), so the scheduler may have placed two of them on Hyper-Threading siblings that share one L1 and exchange no coherence traffic, and the stride-1 runs vary widely (186 → 265 ms, a 43 % spread, against 3.8 % for stride 8). Per-thread times at stride 1 were also uneven (179, 208, 221, 250 ms) while at stride 8 they were nearly identical (169.0–169.8 ms). Comparing the best runs, stride 1 / stride 8 = 186.1 / 165.8 = 1.12×, so the median-based 1.47× depends on the run.
- **Stride 8 vs private = 37.4×.** The private loop keeps the counter in a register and finishes in 4.5 ms (0.076 ns/update, far below one cycle per update), so it was almost certainly auto-vectorized. That gap therefore mixes the cost of a real L1 load + store per iteration (the store-forwarding dependence, 2.83 ns ≈ 10+ cycles at a typical ~4 GHz) with the benefit of vectorization; it is not store-forwarding latency alone. The coherence cost itself is the stride-1 minus stride-8 difference, +1.34 ns per update.
- Stride 4 is 3.6 % slower than stride 8, but the run ranges overlap (170.9–177.3 vs 165.8–172.1 ms), so 2-way sharing is at most barely measurable here.
- Context switches: not available (`null`), because the `resource` module does not exist on Windows.

---

## Q3 — L2 spatial prefetcher and 128-byte pairing (stride 8 vs 16)

Measured: stride 8 = 169,939,300 ns (2.832 ns/update), stride 16 = 165,671,100 ns (2.761 ns/update), ratio 1.026 (stride 16 is 2.5 % faster).

Many Intel cores have an L2 "spatial prefetcher" (adjacent-cache-line prefetch) that treats memory as 128-byte aligned sectors made of an even and an odd 64-byte line. When a core misses on one line, hardware also fetches its buddy in the same sector. With 64-byte spacing (stride 8), thread 0 uses line 0 and thread 1 uses line 1, which are exactly such a pair. The prefetcher can pull the neighbour's line into the core's cache, and when the neighbour writes it, a snoop/invalidate follows: a **secondary invalidation**, although no byte is shared. With 128-byte spacing (stride 16) every thread's line sits in a different sector, so this cannot happen.

**What my data show:** the 2.5 % difference is within run-to-run noise (stride 8 runs 165.8–172.1 ms, stride 16 runs 165.1–177.5 ms; the ranges overlap), so I cannot claim a measurable prefetcher effect on this machine. Possible reasons, untested: the prefetcher may be disabled or ineffective here, the unpinned threads may share L1s, or 4 threads on a client CPU may not generate enough traffic to show it.

64-byte padding still suffers secondary invalidations when (a) the adjacent-line prefetcher is enabled and the two threads' lines are the even/odd halves of one 128 B sector, (b) the hardware has a 128-byte coherence granule (e.g. Apple M-series), or (c) the buffer is not 128-byte aligned so neighbours share a sector.

---

## Q4 — Register promotion vs real memory stores (LLVM IR)

From `worker_strided_accumulate.inspect_llvm()` (kernel body only, wrapper excluded): `store i64` = 5, `load i64` = 5, Python-object references in the kernel = 0, `PyEval_SaveThread` present in the wrapper (GIL released) = True, 311 IR lines in total. (These counts include non-loop loads/stores such as argument and return handling. For the write-up, open the IR and point to the loop's load/store pair.)

A compiler may do **scalar promotion** (LICM): for `buffer[slot] += x` inside a loop, if it can prove nothing else aliases `buffer[slot]`, it loads once before the loop, keeps the value in a register and stores once after. That would erase the memory traffic and the false sharing with it, as my private kernel shows (0.076 ns/update, 37× faster than stride 8).

My loop prevents this. Each iteration loads `v = buffer[slot]` and stores to `buffer[k]` with `k = slot + ((v ^ it) >> 63)`. At run time bit 63 is never set (the counter reaches only 240,000,000), so `k == slot`, but the compiler cannot prove it. The store *may* alias the next iteration's load, and that load depends on the previous store's value, so LLVM must keep a real load and store every iteration, and each one touches the shared line. No `volatile` is used; Numba arrays are plain non-`restrict` pointers and the data dependence alone does the job.

---

## Q5 — GIL masking vs `nogil=True`

Plain Python bytecode threads running `buf[slot] += 1` hold the GIL while executing, so only one thread runs bytecode at any instant and two cores never store to the line at the same time. There are no RFO ping-pongs, hence **no false sharing**. Extra threads only add GIL hand-offs and waits, and no parallelism.

My measurement (1,000,000 updates per thread, stride-1 slots): 1 thread = 216,237,100 ns (216 ns/update); 4 threads = 790,738,400 ns for 4× the total work (198 ns/update aggregate). So 4 threads took **3.66×** as long as 1 thread to do their own 1M updates each, with essentially no throughput gain. Aggregate cost per update stayed at about 200 ns, which is the signature of serialization by the GIL and not of cache-line contention. (Total wall time did not exceed 4× the single-thread time here, so on this interpreter, threads made each thread's progress slower but did not make total throughput worse than serial.)

Hardware cache-line contention is a different cost: cache-to-cache transfers between cores that really run in parallel. It appears only when the GIL is out of the way. With `@njit(nogil=True)` the wrapper releases the GIL (confirmed in the IR), the four native loops run on four cores, and the stride-1 layout was 1.47× slower than padded layouts (4.17 vs 2.83 ns/update), with larger run-to-run variance. This holds for standard CPython builds; free-threaded builds (3.13+) behave differently.
