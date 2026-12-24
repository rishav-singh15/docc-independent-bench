# Issues found

Ten findings from benchmarking DOCC, written up as drafts for
[github.com/daisytuner/docc/issues](https://github.com/daisytuner/docc/issues). Six of them return a wrong answer or
drop a check without a word. One kills the Python process, two make fast loops slow, and one is a missing line in the
install guide. At the end there are [two questions about `main`](#two-questions-about-main).

Every entry was reproduced by the script it names. The scripts need only DOCC and NumPy (the last one also `readelf`), and use numbers
small enough to check by hand:

```bash
make repro        # all ten, or: python repro/issue_01_loop_carried_scalar.py
```

| | What happens | Kind | 0.9.0 | `main`, 23 Dec 2026 | Way around it |
|---|---|---|---|---|---|
| [1](#issue-1-a-value-carried-between-iterations-is-replaced-by-its-starting-constant) | A value carried between loop iterations is replaced by its starting constant | wrong result | yes | yes, other loops | start it from a computed value |
| [2](#issue-2-two-functions-with-the-same-name-run-the-same-machine-code) | Two functions with the same name run the same machine code | wrong result | yes | yes | unique names |
| [3](#issue-3-a-computed-negative-index-leaves-the-array) | A computed negative index leaves the array | wrong result, memory corruption | yes | yes | handle the edge separately |
| [4](#issue-4-a-sum-that-starts-from-0-stays-an-integer) | A sum that starts from `0` stays an integer | wrong result | yes | yes | write `0.0` |
| [5](#issue-5-a-b--b-a-gives-both-names-the-same-value) | `a, b = b, a` gives both names the same value | wrong result | yes | yes | use a temporary |
| [6](#issue-6-raise-and-assert-disappear) | `raise` and `assert` disappear | dropped check | yes | yes | check before calling |
| [7](#issue-7-a-failed-compile-kills-the-python-process) | A failed compile kills the Python process | crash | yes | yes | `build_thread_count=1` |
| [8](#issue-8-normalisation-picks-the-worst-loop-order-for-matrix-multiplication) | Normalisation picks the worst loop order for matrix multiplication | slow | yes | yes | `normalize=False` |
| [9](#issue-9-the-openmp-target-pays-a-division-for-every-element) | The OpenMP target pays a division for every element of a nested loop | slow | yes | yes | `target="sequential"` |
| [10](#issue-10-the-linux-install-guide-leaves-out-two-libraries) | The Linux install guide leaves out two libraries | docs | yes | partly | install them |

**Environment for all of them.** Ubuntu 24.04, x86-64, Python 3.11.18, docc-compiler 0.9.0 from PyPI, clang 21.1.8 from the official
LLVM release. `main` is commit `ab87b0c`, built from source. Issue 1 gives the same wrong number under clang 18, 19, 20 and 21.

**Before filing.** The project's bug template asks for two checks. *Verified on `main`:* done, and recorded in
[`results/repros.json`](results/repros.json). *Not already reported:* none of the eight open issues listed on 23 December 2026 covers
these, but the closed ones have not been searched.

---

## Issue 1: A value carried between iterations is replaced by its starting constant

**Draft title:** `[BUG] ConstantPropagation carries entry constants into loops that overwrite them (silent wrong results)`

A floating-point scalar that starts from a literal and is updated inside a loop can be read as that literal on every iteration.

```python
def total_variation(x, n):
    total = 0.0
    prev = 0.0
    for i in range(n):
        total = total + np.abs(x[i] - prev)
        prev = x[i]
    return total
```

For `x = [1, 2, 4]` the answer is 1 + 1 + 2 = 4. DOCC returns 7, which is 1 + 2 + 4: `prev` was 0 every time. All three CPU targets agree.
Two running sums in one loop are enough to trigger it on 0.9.0, for example Σx and Σx² (21 becomes 16, the last term alone).

This is the bug behind all three wrong kernels in the benchmark. To see how far it reaches, 23 small loops were compared with plain Python
(`repro/loop_shapes.py`, results in [`results/loop_shapes.json`](results/loop_shapes.json)). It breaks eight of them on 0.9.0, among them a one-pass
variance, two dot products in one loop, and a Fibonacci recurrence written with a temporary.

**Cause.** [`constant_propagation.cpp`, lines 234 and 241](https://github.com/daisytuner/docc/blob/v0.9.0/sdfg/src/passes/dataflow/constant_propagation.cpp#L234-L241).
On entering a `While` or a `StructuredLoop` the pass copies every known constant into the body:

```cpp
Env body_env = env; // entry constants still hold at the top of the body
```

They hold on the first iteration. For a scalar that the body overwrites, later iterations see the value from the iteration before. The pass
does forget such scalars after the loop, but not before it.

The effect comes and goes, because the pass skips a read when the same dataflow block also writes the scalar. Whether that is so depends on
how earlier passes merged blocks. On `main` the pass handles loops exactly as before, but the blocks come out differently, so a different set of
loops is hit. Two running sums are right there. A running maximum, which 0.9.0 gets right, is wrong: for `[1, 4, 2]` it returns 2.

**Suggested fix.** Drop the constants of everything the body writes before entering it. [`repro/suggested_fix_issue_01.patch`](repro/suggested_fix_issue_01.patch)
does that and adds two unit tests. It applies to `main` and to `v0.9.0`. On `main` with the patch:

- the two new tests pass (they fail without it), and the pass's eight existing tests still pass;
- all 13 kernel variants in this benchmark are right on all three CPU targets;
- of the 23 small loops, only the two that belong to issues 4 and 5 are still wrong;
- DOCC's Python tests give the same result with and without it: 817 pass, and the same 7 fail for reasons to do with this sandbox (no hardware
  counters, no access token, a changed temporary folder).

**Workaround.** Start the scalar from something that is not a literal. Peeling off the first iteration is usually the natural way: see
[`dbench/kernels/adapted.py`](dbench/kernels/adapted.py).

**Script:** `repro/issue_01_loop_carried_scalar.py`

---

## Issue 2: Two functions with the same name run the same machine code

**Draft title:** `[BUG] Build folder ignores the function body, so same-named functions reuse the first one's library`

```python
def make_shift(amount):
    @native
    def shift(x, n):
        for i in range(n):
            x[i] = x[i] + amount
    return shift

make_shift(1.0)(a, 3)     # adds 1
make_shift(10.0)(b, 3)    # also adds 1
```

The same happens to two unrelated functions that share a name in one file, and to one function compiled first with `normalize=True` and then with
`normalize=False`. In every case the second quietly behaves like the first.

**Cause.** The build folder's name is a hash of the source file, function name, target, some of the options and the argument types
([`python_program.py`, line 223](https://github.com/daisytuner/docc/blob/v0.9.0/python/docc/python/python_program.py#L223)). The body, the closure
and the options `normalize` and `einsum` are not in it. The second function is compiled, but to the same path as the first, and `ctypes.CDLL` then returns
the library that is already loaded under that path.

**Suggested fix.** Add the function's source, its closure values and the remaining options to the hash. A counter or random suffix per build would
also do, since a path that was never loaded cannot be mistaken for another.

**Workaround.** Give every compiled function its own name, or compile in separate processes. Comparing options inside one script is not safe: it
fooled an early experiment here (see [the notes](docs/NOTES.md)).

**Script:** `repro/issue_02_shared_library.py`

---

## Issue 3: A computed negative index leaves the array

**Draft title:** `[BUG] Negative indices computed at run time read and write out of bounds instead of wrapping`

`x[i - 1]` at `i = 0` is the usual spelling of a periodic boundary. Python, NumPy and Numba take the last element. DOCC takes the eight bytes in front
of the array.

```python
def periodic_difference(x, out, n):
    for i in range(n):
        out[i] = x[i] - x[i - 1]
```

With 1000 stored just before `x = [1, 2, 4, 8]`, the first output is −999 instead of −7. Stores do the same: `out[i - 1] = x[i]` writes in front of
`out`, which in a real program is someone else's memory.

**Cause.** The parser adds the array's length only when the *text* of the index starts with a minus sign
([`ast_parser.py`, line 812](https://github.com/daisytuner/docc/blob/v0.9.0/python/docc/python/ast_parser.py#L812)). A literal `x[-1]` therefore works. An
index that has to be computed has already been moved into a temporary by then, and the name of a temporary does not start with a minus sign. That
includes `x[-i - 1]`, the usual way to walk an array from the back: reversing `x` this way returns four values from in front of it.

**Suggested fix.** Wrapping every index costs speed. Not doing it is where DOCC's lead over Numba on the FIR kernel comes from (see the
[README](README.md#one-thread)). Some honest options: wrap when the index cannot be proven non-negative, offer a bounds-checked debug mode, or say in the
documentation that computed negative indices are not supported. Even the last one alone would help.

**Workaround.** Treat the edge separately, or write `x[(i - 1) % n]`.

**Script:** `repro/issue_03_negative_index.py`

---

## Issue 4: A sum that starts from `0` stays an integer

**Draft title:** `[BUG] Scalar initialised with an int literal keeps its type and truncates later float values`

```python
s = 0
for i in range(n):
    s += x[i]
return s
```

Four halves add up to 0. The type of `s` is fixed as int64 at its first assignment, and each new value is cut down to fit. Python, and Numba by type
inference, turn `s` into a float at the first addition.

**Cause.** [`ast_parser.py`, line 1143](https://github.com/daisytuner/docc/blob/v0.9.0/python/docc/python/ast_parser.py#L1143) takes the type from the
constant, and nothing revisits it when a float is assigned later.

**Suggested fix.** Widen the type when a later assignment needs it. Failing that, an error saying "`s` was an int and is assigned a float" would turn a
silent wrong answer into a one-character fix.

**Workaround.** Write `s = 0.0`. Then watch out for issue 1.

**Script:** `repro/issue_04_integer_start.py`

---

## Issue 5: `a, b = b, a` gives both names the same value

**Draft title:** `[BUG] Tuple assignment evaluates left to right instead of all at once`

Python works out the whole right-hand side before assigning anything. DOCC turns `a, b = b, a` into `a = b` followed by `b = a`. The swap is lost, and so is
the usual two-term recurrence `a, b = b, a + b`.

**Cause.** [`ast_parser.py`, line 952](https://github.com/daisytuner/docc/blob/v0.9.0/python/docc/python/ast_parser.py#L952) visits the pairs one at a time.

**Suggested fix.** Evaluate all right-hand sides into temporaries, then assign. This can be skipped when no target appears on the right.

**Workaround.** Use a temporary by hand.

**Script:** `repro/issue_05_tuple_swap.py`

---

## Issue 6: `raise` and `assert` disappear

**Draft title:** `[BUG] raise and assert are compiled to nothing, without a warning`

```python
def checked(x, n):
    if n > 2:
        raise ValueError("n is too large")
    return x[0]
```

With `n = 3` this returns `x[0]`. For `raise` it is deliberate: a [comment in the parser](https://github.com/daisytuner/docc/blob/v0.9.0/python/docc/python/ast_parser.py#L1196-L1202)
explains that exceptions have no counterpart in the SDFG. The list of [supported Python](https://github.com/daisytuner/docc/blob/v0.9.0/docs/python/usage.md) does
not mention it, and code that guards its own inputs is exactly the code that will be surprised.

**Suggested fix.** Warn once at compile time, and add a line to the documentation.

**Workaround.** Check inputs in a plain Python wrapper around the compiled function.

**Script:** `repro/issue_06_raise_and_assert.py`

---

## Issue 7: A failed compile kills the Python process

**Draft title:** `[BUG] Exceptions in build worker threads call std::terminate and abort the interpreter`

If the backend compiler fails, Python dies with `SIGABRT`. `try/except` cannot catch it, and in a notebook it takes the kernel and its variables along. The easiest
way to meet it is to install the package on Ubuntu 24.04, whose repositories have no clang 21, and call the first example.

**Cause.** Compile jobs run on `std::thread` workers, and [`codegen_build_pool.cpp`, line 69](https://github.com/daisytuner/docc/blob/v0.9.0/c-compile/src/compile/codegen_build_pool.cpp#L69)
has no `try` around them. An exception that leaves a `std::thread` ends the process. A failed *link* runs on the calling thread and arrives in Python as an
ordinary `RuntimeError`. So does a failed compile on a machine with a single core, where there are no workers.

**Suggested fix.** Keep a `std::exception_ptr` in the compile state and rethrow it in `await_compiles_finished()`.

**Workaround.** `@native(build_thread_count=1)`.

**Script:** `repro/issue_07_compile_error_aborts.py`

---

## Issue 8: Normalisation picks the worst loop order for matrix multiplication

**Draft title:** `[PERF] StrideMinimization scores flattened subscripts and turns i-k-j matmul into i-j-k`

The source has the cache-friendly `i-k-j` order. The `sequential` and `openmp` targets rewrite it as `i-j-k`, whose inner loop walks down a column of `B`. The results are
correct. This is what it costs on 500 × 500 matrices, one thread:

<!-- ISSUE8:START -->
| Milliseconds | 0.9.0 | `main` |
| --- | ---: | ---: |
| `target="none"` | 69.7 | 62.3 |
| `target="sequential"` | 195 | 190 |
| `target="sequential", normalize=False` | 24.8 | 103 |
<!-- ISSUE8:END -->

On `main` the last row has the good loop order too, but the loop is no longer vectorised. That is the second of the [questions about `main`](#two-questions-about-main).

**Cause.** [`stride_minimization.cpp`, line 181](https://github.com/daisytuner/docc/blob/v0.9.0/opt/src/passes/normalization/stride_minimization.cpp#L181) measures the stride of a loop
variable by the position of the subscript it appears in. When the pass runs, `B[k, j]` has already become the single subscript `j + k*_s0`. A step in `k` (a whole row)
and a step in `j` (one element) then look alike. The tie-break prefers the variable that appears least often as the innermost loop, and that is `k`.

`repro/explain_issue_08.py` replays the rule without DOCC. On the flattened subscripts it chooses `i-j-k`, as shipped. On two-dimensional ones it chooses `i-k-j`, which is what
the [loop-normalisation paper](https://arxiv.org/abs/2412.20179) describes: the legal order with the smallest strides.

**Suggested fix.** Run the scoring on delinearised subscripts, or use the coefficient of each loop variable (here 1 and `_s0`) as its stride.

**Workaround.** `@native(target="sequential", normalize=False)`.

**Script:** `repro/issue_08_matmul_loop_order.py`

---

## Issue 9: The OpenMP target pays a division for every element

**Draft title:** `[PERF] OMPScheduler collapses perfect loop nests; recovering i and j costs a division per element and blocks vectorisation`

```python
for i in range(1, N - 1):
    for j in range(1, N - 1):
        B[i, j] = 0.25 * (A[i - 1, j] + A[i + 1, j] + A[i, j - 1] + A[i, j + 1])
```

With `target="openmp"`, the two loops become one long loop, and `i` and `j` are worked out again for every element with a division and a remainder. The results are
correct. On this machine, two threads need longer than one thread with `target="sequential"` (grid of 2000 × 2000):

<!-- ISSUE9:START -->
| Milliseconds | 0.9.0 | `main` |
| --- | ---: | ---: |
| `target="sequential"`, one thread | 2.61 | 5.29 |
| `target="openmp"`, two threads | 7.99 | 5.89 |
<!-- ISSUE9:END -->

**Cause.** [`omp_scheduler.cpp`, line 103](https://github.com/daisytuner/docc/blob/v0.9.0/opt/src/passes/scheduler/omp_scheduler.cpp#L103), `CollapsePass collapse_pass(applicable_maps, 1)`,
merges every perfect nest into a single loop. Clang does not vectorise the result. On a GPU, or when the outer loop has fewer iterations than there are threads, merging is a
good idea. Here the outer loop alone has 1,998 iterations to hand out.

**Suggested fix.** Collapse only when the outer loop is too short to keep the threads busy. Otherwise make the outer loop parallel and leave the inner one alone.

**Workaround.** `target="sequential"`, if the machine has few cores. With many cores the balance may well tip the other way.

**Script:** `repro/issue_09_openmp_collapse.py`

---

## Issue 10: The Linux install guide leaves out two libraries

**Draft title:** `[DOCS] Linux: libopenblas and libomp are needed to link, but not listed`

The [requirements](https://github.com/daisytuner/docc/blob/v0.9.0/docs/python/quickstart/install.md) for Linux are Python and `clang++-21`. On a machine with only those, the first
call stops at

```
/usr/bin/ld: cannot find -lopenblas: No such file or directory
```

even for a loop that adds two vectors. With OpenBLAS in place, `target="openmp"` stops at `-lomp`. A log of both, taken after removing the packages, is in
[`artifacts/link_failure_clean_machine.log`](artifacts/link_failure_clean_machine.log).

**Cause.** `-lopenblas` is added to every CPU link ([`py_structured_sdfg.cpp`, line 708](https://github.com/daisytuner/docc/blob/v0.9.0/python/bindings/py_structured_sdfg.cpp#L708)).
On `main`, `target="none"` no longer needs it; `sequential` and `openmp` still do.

**Suggested fix.** One line in the guide, `sudo apt-get install libopenblas-dev libomp-21-dev`, or linking OpenBLAS only when a kernel calls it.

**Script:** `repro/issue_10_undocumented_link_libraries.py` (needs the libraries installed, and lists what each kernel depends on)

---

## Two questions about `main`

These are not bug reports, and they do not affect 0.9.0. They are changes noticed while checking the issues above, and worth a look before the next release. Results stay
correct; some loops get slower.

<!-- MAIN_SPEED:START -->
| `sequential`, one thread (ms) | 0.9.0 | `main` | Time on `main` |
| --- | ---: | ---: | ---: |
| FIR filter bank | 62.5 | 314 | 5.0× |
| Stencil, loops, 1000 × 1000 | 36.4 | 45.6 | 1.3× |
| Stencil, slices, 1000 × 1000 | 37.3 | 38.6 | 1.0× |
| Stencil, loops, 1024 × 1024 | 38.5 | 182 | 4.7× |
| Stencil, slices, 1024 × 1024 | 43.0 | 183 | 4.3× |

Everything else that both versions get right takes 0.86 to 1.04 times as long on `main`.
<!-- MAIN_SPEED:END -->

**1. Should a sum of products be a call to `fma`?** Since commit [`1462f00f`](https://github.com/daisytuner/docc/commit/1462f00f) (12 December 2026), `main` writes
`fma(a, b, sum)` where 0.9.0 wrote `a * b + sum`. Clang vectorises a loop around the second. Around the first it gives up, with the remark *"value that could not be
identified as reduction is used outside the loop"*, and dot products run one element at a time. That is what happened to the FIR bank above. Changing this one line back in the
generated C++ restores the old speed and gives the same result up to rounding. `-ffp-contract=fast` fuses the two operations anyway.

A possible way out: inside a `Reduce` loop, where the order of the sum is free in any case, write `a * b + sum` and leave the fusing to clang. For users,
`fuse_fma=False` avoids the call.

**2. Is `sequential` meant to stop vectorising?** In 0.9.0 the documentation says that it "optimizes and vectorizes the code". On `main` it says "without parallelization" instead.
Commit [`bf0cae27`](https://github.com/daisytuner/docc/commit/bf0cae27) (25 November 2026) removed the scheduler that marked inner loops for vectorisation, and the code generator
[still writes](https://github.com/daisytuner/docc/blob/ab87b0c/sdfg/src/codegen/dispatchers/map_dispatcher.cpp#L58) `vectorize(disable)` on every parallel loop without a mark. So clang is
not left to decide: it is told not to. For a stencil that costs about a factor of two when the grid fits in the cache, and
little when it does not. (The exception is a grid whose side is a power of two, where scalar code runs into [a trap of the processor's own](docs/NOTES.md#the-wrong-culprit).) For a matrix
product in the good loop order it costs two to four times.

The change is clearly intended, and `VectorizeTransform` still exists for optimisation
recipes to use. The question is about everybody who runs DOCC without them.

**Script:** `repro/main_vectorisation.py`, to be run under both versions. It changes one thing at a time in the generated code and times the result:

<!-- ABLATION:START -->
| 250 × 250, in cache, one thread, fastest of 40 samples (µs) | 0.9.0 | `main` | `main` with `a * b + c` | `main` without `vectorize(disable)` |
| --- | ---: | ---: | ---: | ---: |
| Dot products of rows | 10.1 | 49.4 | 8.80 | 46.5 |
| Stencil | 14.4 | 32.4 | no such call | 14.6 |
| Matrix product, `i-k-j` | 1,850 | 4,450 | 4,500 | 1,780 |
<!-- ABLATION:END -->

---

## Two suspicions that did not survive

These were on the list at the start and are recorded so that nobody files them.

- *"PyPI says clang 19, the README says clang 21."* The page for 0.9.0 says 21, like the README.
- *"`DOCC_BACKEND_COMPILER` is undocumented."* It is described in [`docs/python/usage.md`](https://github.com/daisytuner/docc/blob/v0.9.0/docs/python/usage.md), and was at the 0.9.0 release.
