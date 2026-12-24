# DOCC in the wild: an independent, correctness-first CPU benchmark

<!-- HEADLINE:START -->
**Headline:** On a 2-core x86 CPU, DOCC 0.9.0 (offline, no remote tuning) returned correct results on 7 of 10 kernel variants. The other 3 compiled cleanly and returned wrong numbers, all from one bug: a running value that starts from a literal such as `0.0` can be frozen at that literal inside a loop. Where the answer was right (counting 3 rewrites that avoid the bug), its single-thread speed was 1.05x that of Numba with fastmath, the like-for-like comparison, and 1.13x that of default Numba (geometric means over 10 variants, size M). Cold compiles took 0.21-0.44 s.
<!-- HEADLINE:END -->

![Single-thread speed of DOCC, C, default Numba and NumPy relative to Numba with fastmath, one row per kernel. Kernels that DOCC computes wrongly have no speed.](figures/headline_speedup_vs_numba.png)

[DOCC](https://github.com/daisytuner/docc) is Daisytuner's open-source compiler. You put `@native` on a Python
function, and it turns the NumPy-style loops inside into C++, compiles that, and runs it. This repository asks the two
questions I would want answered before using it on my own research code:

1. **Is the answer right?**
2. **If it is, how fast is it, and what did the compile cost?**

In that order. Every result here was compared with an independent reference before anything was timed.

This is independent work, not affiliated with Daisytuner. It exists because outside numbers help everyone, the compiler's
authors included. Thank you to them for publishing DOCC with readable source: every bug below could be traced to a cause
because of that.

**Where to go next:** [the issues](ISSUES_FOUND.md), each with a program small enough to check by hand ·
[a reading guide](docs/READING.md) to the ideas behind the kernels and the bugs · [the lab notes](docs/NOTES.md), wrong
turns included.

---

## The kernels

Six problems, ten ways of writing them. The variants matter as much as the problems: a compiler should not care how a
loop is spelled.

| | Kernel | Variants | Why it is here |
|---|---|---|---|
| K1 | **Hawkes log-likelihood**, `R_i = e^(−βΔ_i)(1 + R_(i−1))` | indexed, carried scalar, two-pass | Every step needs the one before, so NumPy has no vectorised form. The everyday reason to want a compiler. |
| K2 | **Hawkes, four time scales, with gradient** | one | Small inner loops, an array output and a returned scalar at once. |
| K3 | **Bundle adjustment**, residual and 2×12 Jacobian per observation | one | Fifty scalars, trigonometry, a branch, and indices that come out of other arrays. |
| K4 | **2-D Jacobi stencil**, 50 sweeps | loops, slices | The classic memory-bound kernel. |
| K5 | **Matrix multiplication** | `i-k-j` loops, `A @ B` | Loop order, and whether `@` reaches a BLAS library. |
| K6 | **FIR filter bank**, 8 filters of 64 taps | one | The front end of an EEG pipeline: many short dot products. |

The formulas are in the docstrings of [`dbench/kernels/`](dbench/kernels). The references are checked too: the Hawkes
recursion against its O(n²) definition, the gradient and the Jacobian against finite differences, the rest against
NumPy and SciPy.

Where DOCC got a kernel wrong, the original stays in the tables as wrong, and an **adapted** version sits below it: the
smallest rewrite that avoids the bug, so that there is still a speed to talk about.

## The implementations

CPython, Numba and DOCC all receive [exactly the same function](dbench/kernels). Only the C is separate.

| Name | What it is |
|---|---|
| CPython | The source as written. Slow, and right by definition. |
| NumPy / SciPy | Slices, `@`, `lfilter`, batched matrix products. |
| Numba | `njit`, and `njit(fastmath=True)`; `parallel=True` with `prange` on the outer loop. |
| DOCC none | `@native`, the default. Documented as compiling the function as is; vectorisation is off. |
| DOCC sequential | `@native(target="sequential", category="desktop")`. The optimising single-core target, and the main subject. |
| DOCC openmp | `@native(target="openmp", category="desktop")`. |
| C | Hand-written, `gcc -O3 -march=native`, with and without `-ffast-math`, and with OpenMP. |

**Which comparison is fair?** DOCC always passes `-fassociative-math -freciprocal-math -ffp-contract=fast` to clang, which
lets it reorder sums. Default Numba and plain `-O3` may not do that. So the like-for-like rivals are Numba with
`fastmath=True` and C with `-ffast-math`. Default Numba is reported as well, because it is what most people run.

## How it was measured

- One measurement per fresh process. Cold DOCC cache (an empty `DOCC_TMP`) and Numba `cache=False`, so compile times are
  real ones.
- **Correctness is checked before timing.** Rows that fail are excluded from every speedup.
- Three warm-up calls, then repeats until there are at least 20 and at least 0.5 s of them (at most 200). Medians and
  interquartile ranges. Calls slower than a second get one warm-up and at least 5 repeats.
- Three rounds of everything, then more where three turned out to be too few: nine at the headline size, seven for the curves and the thread-scaling table. Some processes on
  this virtual machine run at half speed from start to finish. Every round has a new random order. The reported time is the median of the round medians.
- Single-thread runs are pinned to one core and are the primary result. Multi-thread results are separate.
- A measurement waits until the one-minute load is below the core count plus one half, and is repeated if it was not.
- Speedups carry 95% bootstrap intervals that resample **rounds first and repeats second**. Two processes differ more than
  two calls in one process, and an interval that ignores that comes out too narrow.
- Compile time is the first call minus a warm one. It includes each JIT's own start-up.

## Results

### Right or wrong

![Correct and wrong results for every kernel variant and implementation. DOCC gets three Hawkes variants wrong on all of its targets.](figures/correctness_matrix.png)

The three red rows are one bug, [issue 1](ISSUES_FOUND.md#issue-1-a-value-carried-between-iterations-is-replaced-by-its-starting-constant). It strikes before DOCC
starts optimising, so every target and every option shares it.

### One thread

<!-- RUNTIMES:START -->
Milliseconds, one thread, size M: 100,000 events or observations, a grid of 1024 × 1024, matrices of 512 × 512, 1,000,000 samples. The last column is a speedup with its 95% interval; above 1 means DOCC is faster.

| Kernel | NumPy / SciPy | Numba | Numba fastmath | C -O3 -ffast-math | DOCC none | DOCC sequential | DOCC sequential vs Numba fastmath |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hawkes, indexed | – | 1.95 | 2.02 | 1.61 | 1.76 | 1.74 | **1.16×** [0.99, 1.27] |
| Hawkes, carried scalar | – | 2.04 | 2.07 | 1.66 | ✗ wrong | ✗ wrong | – |
| Hawkes, carried scalar (adapted) | – | 2.04 | 2.06 | – | 1.68 | 1.76 | **1.17×** [1.15, 1.22] |
| Hawkes, two-pass | – | 2.06 | 1.88 | 1.68 | ✗ wrong | ✗ wrong | – |
| Hawkes, two-pass (adapted) | – | 2.04 | 1.98 | – | 1.65 | 1.58 | **1.25×** [1.10, 1.70] |
| Hawkes, 4 scales + gradient | – | 6.88 | 6.57 | 4.68 | ✗ wrong | ✗ wrong | – |
| Hawkes, 4 scales + gradient (adapted) | – | 6.66 | 6.51 | – | 5.65 | 5.66 | **1.15×** [1.03, 1.40] |
| Bundle adjustment | 91.7 | 5.87 | 4.70 | 5.17 | 5.16 | 5.19 | **0.91×** [0.84, 0.99] |
| Stencil, loops | 203 | 42.9 | 43.5 | 67.2 | 178 | 36.7 | **1.19×** [1.04, 1.36] |
| Stencil, slices | 196 | 157 | 151 | – | 169 | 41.8 | **3.62×** [3.30, 3.78] |
| Matmul, loops | 6.23 | 35.1 | 28.8 | 28.9 | 86.2 | 377 | **0.08×** [0.06, 0.09] |
| Matmul, @ | 6.21 | 6.19 | 6.26 | – | 6.69 | 7.03 | **0.89×** [0.80, 0.96] |
| FIR filter bank | 139 | 269 | 197 | 99.6 | 64.3 | 61.5 | **3.20×** [2.99, 3.63] |
<!-- RUNTIMES:END -->

<!-- GEOMEANS:START -->
| DOCC sequential against | Geometric mean | Kernels | Faster on | Slower on | Best | Worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Numba fastmath (like for like) | 1.05× | 10 | 6 | 3 | 3.62× (Stencil, slices) | 0.08× (Matmul, loops) |
| Numba, default | 1.13× | 10 | 8 | 2 | 4.38× (FIR filter bank) | 0.09× (Matmul, loops) |
| C, `-O3 -ffast-math` | 0.80× | 8 | 2 | 3 | 1.83× (Stencil, loops) | 0.08× (Matmul, loops) |
| C, `-O3` | 0.90× | 9 | 3 | 3 | 3.30× (FIR filter bank) | 0.08× (Matmul, loops) |
| NumPy / SciPy | 1.57× | 6 | 4 | 2 | 17.69× (Bundle adjustment) | 0.02× (Matmul, loops) |
<!-- GEOMEANS:END -->

"Faster on" counts kernels whose whole interval lies above 1, "slower on" those whose whole interval lies below.

<!-- READING:START -->
**The average hides the story.** Against Numba with fastmath it is 1.05×, made of values from 0.08× to 3.62×.
Three things explain most of that spread:

- **Array slices are DOCC's best case.** It compiles `B[1:-1, 1:-1] = 0.25 * (A[:-2, 1:-1] + …)` into one loop without temporary arrays, so the
  stencil costs about the same written with slices (41.8 ms) as with loops (36.7 ms). Numba with fastmath needs 151 ms and 43.5 ms.
- **The lead on the FIR bank has two ordinary causes.** Numba tests every index for a negative value, because Python allows `x[-1]`. Tell it that the
  index is unsigned, and its time falls from 202 to 69 ms, next to 66 ms for DOCC. And the C baseline goes through gcc: the same C takes 100 ms from gcc
  and 70 ms from clang. DOCC gives you both for free, but it gives up the negative index to do so ([issue 3](ISSUES_FOUND.md#issue-3-a-computed-negative-index-leaves-the-array)).
- **Loop matmul is DOCC's worst case.** Its normalisation stage turns a good loop order into a bad one
  ([issue 8](ISSUES_FOUND.md#issue-8-normalisation-picks-the-worst-loop-order-for-matrix-multiplication)). With that stage switched off it takes 29.4 ms.
<!-- READING:END -->

![Time per unit of work against problem size for six kernels](figures/runtime_vs_size.png)

### Two percent smaller

The grids and matrices above have sides that are powers of two, as benchmarks usually do. That turns out to be an unlucky choice. These are the same kernels with sides about 2% shorter:

<!-- POWER:START -->
| Milliseconds, one thread | Numba fastmath | C -O3 -ffast-math | DOCC none | DOCC sequential |
| --- | ---: | ---: | ---: | ---: |
| Stencil, loops, side 1000 → 1024 | 34.2 → 43.5 | 32.9 → 67.2 | 39.9 → 178 | 34.8 → 36.7 |
| Stencil, slices, side 1000 → 1024 | 144 → 151 | – | 38.3 → 169 | 36.7 → 41.8 |
| Matmul, loops, side 500 → 512 | 26.9 → 28.8 | 23.7 → 28.9 | 76.0 → 86.2 | 166 → 377 |

The stencil has 5% less to do, and the product 7%. The time falls by far more: for C from 67.2 to 32.9 ms, for DOCC's default target from 178 to 39.9 ms.
On this processor, two arrays that lie a whole number of mebibytes apart get in each other's way. A grid of 1024 × 1024 doubles fills exactly 8 MiB, and
NumPy puts the next one right behind it. (The lab notes tell [how this was found](docs/NOTES.md#the-wrong-culprit), after first blaming something else.)
The loop matmul has a more ordinary problem: steps of 4096 bytes down a column keep landing in the same few places of the cache.

Two conclusions survive the change and one does not. Slices are still DOCC's best case, and the loop matmul is still its worst. But DOCC's lead on the plain
stencil exists only at 1024, where its wide vectors suffer less from the collision. At 1000 the loop waits for memory, whoever compiled it.
With the smaller sizes, the average against Numba with fastmath is 1.13× instead of 1.05×.
<!-- POWER:END -->

### The price of a call, and of a compile

<!-- OVERHEAD:START -->
| Entering a compiled kernel | Microseconds per call |
| --- | ---: |
| Numba | 0.14 |
| C through ctypes | 2.0 |
| DOCC, handle from `f.compile(...)` | 5.2 |
| DOCC, calling the decorated function | 63 |
<!-- OVERHEAD:END -->

A decorated function is convenient, but slow to enter. On every call DOCC works out the argument types again, looks up the function's source file and hashes a folder name, and only then looks in
its cache. For a kernel that runs for less than a millisecond or so, call the handle that `f.compile(...)` returns instead.

<!-- COMPILE:START -->
| Kernel | gcc -O3 (s) | Numba (s) | Numba fastmath (s) | DOCC sequential (s) | DOCC calls to beat NumPy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hawkes, indexed | 0.08 | 0.34 | 0.32 | 0.22 | – |
| Hawkes, carried scalar | 0.08 | 0.33 | 0.33 | 0.22 | – |
| Hawkes, carried scalar (adapted) | – | 0.33 | 0.33 | 0.21 | – |
| Hawkes, two-pass | 0.08 | 0.34 | 0.35 | 0.21 | – |
| Hawkes, two-pass (adapted) | – | 0.36 | 0.37 | 0.21 | – |
| Hawkes, 4 scales + gradient | 0.10 | 0.58 | 0.59 | 0.23 | – |
| Hawkes, 4 scales + gradient (adapted) | – | 0.61 | 0.65 | 0.25 | – |
| Bundle adjustment | 0.20 | 0.59 | 0.59 | 0.43 | 5 |
| Stencil, loops | 0.08 | 0.44 | 0.44 | 0.27 | 2 |
| Stencil, slices | – | 3.61 | 3.71 | 0.33 | 3 |
| Matmul, loops | 0.14 | 0.36 | 0.35 | 0.28 | never |
| Matmul, @ | 0.14 | 0.71 | 0.71 | 0.44 | never |
| FIR filter bank | 0.06 | 0.36 | 0.35 | 0.24 | 4 |
<!-- COMPILE:END -->

The last column says how many calls it takes before DOCC, compile included, beats just calling NumPy. A dash means there is
no NumPy version to beat, or that DOCC's answer was wrong.

![Cold compile time of DOCC, Numba and gcc for every kernel variant](figures/compile_cost.png)

### One option worth knowing

`normalize=False` skips the stage that rewrites loop nests into a standard form. It rescues the loop matmul and makes little difference to everything else here. It does not cure the wrong results.

<!-- NORMALIZE:START -->
| Kernel | DOCC sequential (ms) | with `normalize=False` (ms) | Speedup from turning it off |
| --- | ---: | ---: | ---: |
| Hawkes, indexed | 1.74 | 1.74 | 1.00× |
| Hawkes, carried scalar (adapted) | 1.76 | 1.75 | 1.00× |
| Hawkes, two-pass (adapted) | 1.58 | 1.73 | 0.92× |
| Hawkes, 4 scales + gradient (adapted) | 5.66 | 5.67 | 1.00× |
| Bundle adjustment | 5.19 | 4.80 | 1.08× |
| Stencil, loops | 36.7 | 40.5 | 0.91× |
| Stencil, slices | 41.8 | 39.6 | 1.06× |
| Matmul, loops | 377 | 29.4 | 12.81× |
| Matmul, @ | 7.03 | 6.34 | 1.11× |
| FIR filter bank | 61.5 | 57.4 | 1.07× |
<!-- NORMALIZE:END -->

### Two threads

![Speedup from one to two threads for Numba, DOCC and C with OpenMP](figures/scaling_threads.png)

<!-- SCALING:START -->
Speedup from 1 to 2 threads, with the 2-thread time in milliseconds.

| Kernel (size) | Numba parallel | DOCC openmp | C OpenMP |
| --- | ---: | ---: | ---: |
| Bundle adjustment (L) | 1.84× (12.9) | 1.96× (14.5) | 2.03× (12.7) |
| Stencil, loops (L) | 1.85× (105) | 1.06× (160) | 1.97× (154) |
| Stencil, slices (L) | 1.99× (431) | 1.90× (514) | – |
| Matmul, loops (L) | 1.83× (190) | 3.05× (2,960) | 1.74× (206) |
| Matmul, @ (L) | – | 1.63× (30.6) | – |
| FIR filter bank (M) | 1.98× (134) | 1.93× (44.0) | 1.92× (104) |

Each number compares an implementation with itself, so a good one can hide a slow start. Three of DOCC's rows need a word of explanation. The stencil with loops is not made
parallel at all. The stencil with slices scales well, but from a poor start: on one thread, `openmp` needs 209 ms at size M where `sequential` needs 41.8 ms
([issue 9](ISSUES_FOUND.md#issue-9-the-openmp-target-pays-a-division-for-every-element)). And the loop matmul gains more than two threads can give only because its loop order is so bad for the
cache ([issue 8](ISSUES_FOUND.md#issue-8-normalisation-picks-the-worst-loop-order-for-matrix-multiplication)).
<!-- SCALING:END -->

### Rounding

Reordering sums changes the last digits. This is how much, at worst, over all sizes:

<!-- PRECISION:START -->
| Largest relative error | Numba | Numba fastmath | C -ffast-math | DOCC sequential | DOCC, no FMA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hawkes, 4 scales + gradient (adapted) | 1.0e-12 | 1.0e-12 | 1.8e-11 | 1.0e-12 | 1.0e-12 |
| Bundle adjustment | 7.1e-11 | 7.5e-11 | 7.5e-11 | 7.5e-11 | 7.5e-11 |

All of this is rounding. The tolerance is 1e-7, and the smallest error among the wrong results is 636%, so nothing here is a close call. Switching off fused multiply-adds
(`fp_contract=False`) makes no difference at this level.
<!-- PRECISION:END -->

## Issues found

<!-- ISSUES:START -->
| | What happens | Kind | 0.9.0 | `main`, 23 Dec 2026 | Way around it |
|---|---|---|---|---|---|
| [1](ISSUES_FOUND.md#issue-1-a-value-carried-between-iterations-is-replaced-by-its-starting-constant) | A value carried between loop iterations is replaced by its starting constant | wrong result | yes | yes, other loops | start it from a computed value |
| [2](ISSUES_FOUND.md#issue-2-two-functions-with-the-same-name-run-the-same-machine-code) | Two functions with the same name run the same machine code | wrong result | yes | yes | unique names |
| [3](ISSUES_FOUND.md#issue-3-a-computed-negative-index-leaves-the-array) | A computed negative index leaves the array | wrong result, memory corruption | yes | yes | handle the edge separately |
| [4](ISSUES_FOUND.md#issue-4-a-sum-that-starts-from-0-stays-an-integer) | A sum that starts from `0` stays an integer | wrong result | yes | yes | write `0.0` |
| [5](ISSUES_FOUND.md#issue-5-a-b--b-a-gives-both-names-the-same-value) | `a, b = b, a` gives both names the same value | wrong result | yes | yes | use a temporary |
| [6](ISSUES_FOUND.md#issue-6-raise-and-assert-disappear) | `raise` and `assert` disappear | dropped check | yes | yes | check before calling |
| [7](ISSUES_FOUND.md#issue-7-a-failed-compile-kills-the-python-process) | A failed compile kills the Python process | crash | yes | yes | `build_thread_count=1` |
| [8](ISSUES_FOUND.md#issue-8-normalisation-picks-the-worst-loop-order-for-matrix-multiplication) | Normalisation picks the worst loop order for matrix multiplication | slow | yes | yes | `normalize=False` |
| [9](ISSUES_FOUND.md#issue-9-the-openmp-target-pays-a-division-for-every-element) | The OpenMP target pays a division for every element of a nested loop | slow | yes | yes | `target="sequential"` |
| [10](ISSUES_FOUND.md#issue-10-the-linux-install-guide-leaves-out-two-libraries) | The Linux install guide leaves out two libraries | docs | yes | partly | install them |
<!-- ISSUES:END -->

Full reports, with causes, workarounds and environment, are in [ISSUES_FOUND.md](ISSUES_FOUND.md). The programs are in
[`repro/`](repro). The same file ends with [two questions about `main`](ISSUES_FOUND.md#two-questions-about-main), where dot products
and small stencils currently run slower than in 0.9.0.

## Where it ran

<!-- ENV:START -->
|  |  |
| --- | --- |
| CPU | Intel(R) Xeon(R) Processor @ 2.10GHz, 2 cores, virtual machine (KVM) |
| Vector units | AVX-512 |
| Memory | 15.7 GiB |
| System | Ubuntu 24.04.5 LTS, Linux 6.18.44-fc-v5705 |
| Python | 3.11.18, NumPy 2.4.6, SciPy 1.17.1 |
| DOCC | docc-compiler 0.9.0, remote tuning off |
| DOCC's compiler | clang version 21.1.8, OpenMP runtime `libomp.so.5` |
| Numba | 0.68.1 (llvmlite 0.50.0) |
| C compiler | gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0 |
| Run | 3,388 measurements in 156 minutes on 2026-12-24: 3 rounds of everything, plus the extra rounds listed in `configs/default.yaml` |
<!-- ENV:END -->

## Run it yourself

```bash
bash scripts/setup_system.sh && source .docc_env     # gcc, OpenBLAS, OpenMP, clang
pip install -r requirements-dev.txt                  # Python 3.11
make smoke                                           # two minutes, every kernel once
make repro                                           # the ten issues
make bench                                           # the published run, about three hours
make extras figures                                  # side questions, then figures and tables
pip install -r requirements.txt && streamlit run streamlit_app.py
```

The tests treat DOCC's known bugs as *strict* expected failures. If a new release fixes one, `make test` goes red and says which,
so the claims above cannot quietly go stale.

## What this does not show

- **One machine, one version.** Two virtual cores say little about parallel scaling, and other CPUs will shift the ratios.
- **DOCC ran offline.** Its transfer tuning looks up known optimisations in Daisytuner's database and needs an access token. That is
  the part of the product meant to improve with use, and it is not measured here.
- **Python on a CPU only.** No C/C++ or PyTorch frontend, no CUDA, no ROCm, and nothing about Daisyflow.
- **I picked the kernels.** Four of the ten are Hawkes likelihoods, the kind of loop that triggers issue 1, and one of those was included
  because an early probe had already shown it going wrong. The share of wrong results here is not an estimate of how often DOCC goes wrong.
- **The published paper is not contradicted.** [A Priori Loop Nest Normalization](https://arxiv.org/abs/2412.20179) reports average speedups
  of 9.04× over NumPy, 3.92× over Numba and 1.47× over DaCe on other benchmarks, other hardware and with tuning. These runs neither
  confirm nor refute that.

## References

The papers behind the kernels, the compiler and the statistics are in the [reading guide](docs/READING.md#references), with a note on what
each one is good for.

---

Rishav Singh, [github.com/rishav-singh15](https://github.com/rishav-singh15). MIT licence.
