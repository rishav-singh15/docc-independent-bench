# Repro programs

One small program per issue in [ISSUES_FOUND.md](../ISSUES_FOUND.md). Each prints what plain Python gives (`EXPECTED`), what DOCC gives
(`ACTUAL`), and `PASS` or `FAIL`. The exit code is 1 while the issue exists and 0 once it is gone.

```bash
source ../.docc_env                          # DOCC needs a clang; see scripts/setup_system.sh
python issue_01_loop_carried_scalar.py       # one of them
python ../scripts/run_repros.py              # all of them
```

They need only `docc-compiler` and `numpy`, and import nothing from this repository, so any of them can be pasted into a bug report.

| Script | What to look for on 0.9.0 |
|---|---|
| `issue_01_loop_carried_scalar.py` | Total variation of 1, 2, 4 is 4; DOCC says 7. The sum of squares is 21; DOCC says 16. (The running maximum is right on 0.9.0 and wrong on `main`.) |
| `issue_02_shared_library.py` | "Shift by 10" adds 1. "Product of 3 and 4" returns 7. |
| `issue_03_negative_index.py` | The marker value 1000 from outside the array turns up in a result, and is overwritten by a store. |
| `issue_04_integer_start.py` | Four halves add up to 0. |
| `issue_05_tuple_swap.py` | Swapping 1 and 2 gives 2 and 2. |
| `issue_06_raise_and_assert.py` | Both checks are ignored and a value comes back. |
| `issue_07_compile_error_aborts.py` | A child process dies with `SIGABRT` inside a `try`. With `build_thread_count=1` the same error can be caught. |
| `issue_08_matmul_loop_order.py` | `sequential` takes several times as long as the same target with normalisation switched off. |
| `issue_09_openmp_collapse.py` | Two threads take longer than one, and the generated C++ divides for every element. |
| `issue_10_undocumented_link_libraries.py` | A vector addition depends on OpenBLAS. |

The other files:

- `loop_shapes.py` compares 23 small loops with plain Python and prints which ones DOCC gets wrong. It takes about half a minute.
- `main_vectorisation.py` belongs to the [two questions about `main`](../ISSUES_FOUND.md#two-questions-about-main). Run it under 0.9.0 and under `main`.
- `explain_issue_08.py` replays DOCC's loop-order rule in Python. It runs without DOCC.
- `suggested_fix_issue_01.patch` is a fix for issue 1 with two unit tests. From a DOCC checkout (`main` or `v0.9.0`): `git apply suggested_fix_issue_01.patch`.

**Comparing versions.** `../scripts/run_repros.py --python /path/to/other/venv/bin/python --record "some name"` runs the same programs with another DOCC and adds a
column to `results/repros.json`. That is how the `main` column in ISSUES_FOUND.md was made. `loop_shapes.py --record "some name"` and
`../scripts/check_kernels.py --python ... --record "some name"` do the same for the small loops and for the benchmark's own kernels. Without `--record`, all three only print, so checking your own
machine leaves the published results alone.
