# Changelog

## 1.0.0, 2026-12-24

First release, against docc-compiler 0.9.0.

- Ten kernel variants in six families, and three adapted rewrites, checked against independent references.
- Implementations in CPython, NumPy, Numba (three modes), DOCC (five settings) and C (three builds).
- One process per measurement, correctness before timing, two-level bootstrap intervals.
- Ten draft issues with programs that reproduce them, checked on 0.9.0 and on `main` at `ab87b0c`. A tested fix for the first.
- A Streamlit app that reads the results.

### Where this differs from the original plan

- **clang 21, not an older one.** The plan expected a fallback to clang 18 to 20. The official LLVM release provides 21.1.8, so the published numbers use the compiler DOCC asks for.
- **More rounds where they matter.** The plan had three. This virtual machine sometimes runs a whole process at half speed, so the headline size got nine rounds,
  and the thread-scaling rows and the curves against problem size seven.
- **One more size.** `Mminus` is M made 2% smaller. The planned sizes are powers of two, which turned out to distort the stencil and the loop matmul.
- **Intervals resample rounds as well as repeats.** The plan had repeats only, which ignores the variation between processes.
- **Speedups are points on a log axis, not bars.** A ratio has no natural zero for a bar to start from.
- **Two more DOCC settings:** the default target (`none`), and `sequential` with `normalize=False`.
- **Two suspected documentation problems were dropped,** because they do not hold for 0.9.0.
