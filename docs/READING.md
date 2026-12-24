# A reading guide

This repository looks like a table of timings, but most of what it taught came from asking "why?" about
individual numbers. This guide collects those questions. Start with whichever one bothers you; none of the
sections depends on another.

1. [Follow one bug through a compiler](#1-follow-one-bug-through-a-compiler) (ten minutes, the best place to start)
2. [The idea that broke](#2-the-idea-that-broke)
3. [Why Hawkes likelihoods make a good stress test](#3-why-hawkes-likelihoods-make-a-good-stress-test)
4. [Bundle adjustment on one page](#4-bundle-adjustment-on-one-page)
5. [Why loop order matters so much](#5-why-loop-order-matters-so-much)
6. [What "correct" means when sums may be reordered](#6-what-correct-means-when-sums-may-be-reordered)
7. [Timing without fooling yourself](#7-timing-without-fooling-yourself)
8. [A route through the code](#8-a-route-through-the-code)

---

## 1. Follow one bug through a compiler

Here is a function you could check on paper.

```python
def sum_and_sum_of_squares(x, n):
    s = 0.0
    m = 0.0
    for i in range(n):
        s = s + x[i]
        m = m + x[i] * x[i]
    return s, m
```

For `x = [1, 2, 4]` the answer is 7 and 21. DOCC 0.9.0 returns 7 and 16.

Sixteen is a strange number to get. It is 4², the last term of the sum and nothing else. So `m` was not
adding up; it was being started afresh on every pass through the loop. And yet `s`, one line above it, is fine.

DOCC will show its work. With `DOCC_DEBUG=dump` it writes the program out after every stage, and the loop body
can be read like a before-and-after picture:

| Stage | What happens to `m` |
|---|---|
| `py0.parsed` | `tmp_5 = tmp_4 + m`, then `m = tmp_5` |
| `py2.expanded` | the same |
| `py3.1.pre-fusion` | `m = tmp_4 + 0.0` |

Python was read correctly. Somewhere inside the simplification stage, "the value of `m`" turned into "zero".
The C++ that comes out the other end faithfully computes the wrong thing, which is why four different versions
of clang agree on the wrong answer.

There is a pass in that stage called `ConstantPropagation`. It walks through the program with a notebook of
facts such as "`m` holds 0.0", and replaces reads of `m` by the constant while the fact holds. When it reaches a
loop it does this ([source](https://github.com/daisytuner/docc/blob/v0.9.0/sdfg/src/passes/dataflow/constant_propagation.cpp)):

```cpp
Env body_env = env;                      // take the whole notebook into the loop
auto written = process_sequence(...);    // rewrite the body using it
for (auto& name : written) env.erase(name);
```

The last line shows that the author thought about loops: whatever the body writes is forgotten *afterwards*.
What is missing is forgetting it *before*. "`m` holds 0.0" is true on the first iteration and false on every
later one.

And `s`? The pass leaves a read alone if the same block of dataflow also writes that variable. Whether a read and
its write share a block depends on how earlier passes happened to merge things. From the outside that makes the
bug look moody: the same line of Python can be right in one loop and wrong in the next.

`repro/issue_01_loop_carried_scalar.py` is the runnable version, and `repro/suggested_fix_issue_01.patch` is a
fix with two regression tests.

## 2. The idea that broke

Constant propagation is one of the oldest tricks in compilers, and loops are the oldest trap in it.

Picture the top of a loop as a place where two roads meet. One comes from the code before the loop. The other
comes back from the end of the previous iteration. A variable is a constant at that point only if **both** roads
bring the same value. In the example above, the first road brings `m = 0.0` and the second brings
`m = whatever it was plus x[i]²`, so nothing can be said about `m`.

There are two honest ways to handle this. The thorough one assumes the best, goes round the loop, and withdraws
any fact the second road contradicts, until nothing changes. The simple one looks ahead, finds every variable the
loop writes, and drops those facts at the door. The suggested patch does the simple one.

*To read next:* Wegman and Zadeck (1991), the classic treatment of the thorough way.

## 3. Why Hawkes likelihoods make a good stress test

A Hawkes process models events that provoke more events: aftershocks, trades, spikes in a neuron. Every past event
raises the current rate a little, and the effect fades exponentially. To score a sequence of events you need, at each
one, the faded sum of everything before it:

```
R_i = Σ_{j<i} exp(−β (t_i − t_j))
```

Done literally, that is a double loop, and a million events would need half a trillion exponentials. But an
exponential forgets in a very convenient way. Everything that `R` remembered at the previous event has faded by one
common factor, so

```
R_i = exp(−β (t_i − t_{i−1})) · (1 + R_{i−1})
```

and a single pass is enough. The price is that step *i* now needs step *i − 1*. NumPy has no vectorised form for that,
and it cannot be split across cores without changing the algorithm. This is the kind of loop people reach for a
compiler *for*.

It is also a loop that carries values from one iteration to the next in three or four scalars at once, which is
exactly the pattern in section 1. Three of the four Hawkes kernels here came back wrong. Read the headline with that in
mind. The suite leans on the weak spot: one of the three, the version with a carried `prev`, was included because an
early probe had already shown it going wrong. The other two were a surprise.

*To read next:* Hawkes (1971) for the process, Ozaki (1979) for this recursion, Ogata (1981) for the simulation
method in `dbench/inputs.py`.

## 4. Bundle adjustment on one page

Take many photos of a scene. Bundle adjustment asks: which camera positions and which 3-D points would best explain
where every point landed in every photo? The inner loop of any solver computes, for each observation, how far off
the prediction is and how that error responds to each unknown.

A point `X` moves into the camera's frame, gets projected, and is bent by the lens:

```
P = R X + t        p = −(P_x, P_y) / P_z        u = f · (1 + k₁|p|² + k₂|p|⁴) · p
```

The minus sign is a convention of the BAL dataset: its cameras look down their own negative z axis.

The one subtle step is the derivative with respect to rotation. Rotations do not add, so instead of perturbing the
three angle-axis numbers, nudge the rotation from the left by a tiny extra turn δ. To first order

```
exp([δ]×) R X  ≈  R X + δ × (R X)      so      ∂P/∂δ = −[R X]×
```

and everything else is the chain rule. Signs are easy to get wrong here, which is why `tests/test_ba_jacobian.py`
checks every column against finite differences, and why the kernel is written twice, once as unrolled scalars and once
as matrix products.

For a compiler, this kernel is the opposite of the last one: no dependence between observations, but 50 named
scalars, a branch, sines and cosines, and array indices that come out of other arrays. DOCC compiled it correctly on
the first try.

*To read next:* Agarwal et al. (2010), whose datasets are still the standard ones.

## 5. Why loop order matters so much

Multiply two matrices with three nested loops, and you can order the loops six ways. All six do the same arithmetic.
What differs is how the innermost loop walks through memory.

With `i-k-j`, the inner loop moves along a row of `B` and a row of `C`. Neighbours in memory arrive together in one
cache line, and the CPU can multiply eight at a time. With `i-j-k`, the inner loop moves *down a column* of `B`. Each
step lands a whole row further on, so nearly every step needs a new cache line, and there is nothing to batch.

DOCC's authors know this better than most. Their paper on loop normalisation proposes putting every loop nest into a
standard form, and picks the order with the smallest memory strides. So it was odd to find that the optimising target
turned `i-k-j` into `i-j-k`, and that switching the normalisation off made the kernel several times faster.

The reason turned out to be small and rather human. The pass estimates a loop's stride from *which subscript* its
variable appears in, which works for `B[k, j]`. But when the pass runs, `B[k, j]` has already been flattened to
`B[j + k*N]`. There is only one subscript now, `k` and `j` are both in it, and a stride of N looks like a stride of 1.
`repro/explain_issue_08.py` replays the rule in forty lines, without DOCC, on both spellings of the same access.

The OpenMP target has a related surprise. It merges the loops over `i` and `j` into one long loop, so that there is
more to share out between threads, and then has to work out `i` and `j` again for every element. That takes an integer
division, one of the slower things a CPU can do, in a loop whose real work is a few additions. On the machine used here, `openmp` with two threads
takes longer than `sequential` with one (issue 9). Sharing out only the outer loop would have been enough.

*To read next:* Trümper et al. (2024) on loop normalisation; Ben-Nun et al. (2019) for the dataflow graphs underneath;
Trümper et al. (2023) for transfer tuning, the part of DOCC that this benchmark could not exercise.

## 6. What "correct" means when sums may be reordered

Add three numbers in floating point and the answer can depend on which two you add first. The rules say a compiler
must respect the order you wrote. That rule is expensive: a sum over an array becomes one long chain, and the
CPU's wide vector units sit idle.

DOCC always asks clang to relax it. So do Numba with `fastmath=True` and C with `-ffast-math`. That is a legitimate
choice, and it has two consequences here:

- *Correct* cannot mean *identical*. Reductions are allowed a relative error of 1e-7 for these implementations and
  1e-9 for the strict ones. Observed rounding differences are far smaller than either; the wrong results are far larger.
- DOCC's fair rival is Numba *with* fastmath. Against default Numba it would win some races just by playing under
  different rules.

*To read next:* Goldberg (1991), long and worth it.

## 7. Timing without fooling yourself

Four habits did most of the work.

**Check the answer before starting the clock.** The miscompiled Hawkes kernels are fast. A benchmark that only timed
them would have reported good news.

**Use a new process for every measurement.** This was meant to keep caches and thread pools apart. It ended up doing
more: DOCC can hand one function the machine code of another when both live in the same process (issue 2). An
experiment that switched one of its options off and on inside a single script timed the same code twice, and looked
perfectly plausible while doing so.

**Ask which kind of luck you are averaging out.** Two hundred calls in one process agree with each other nicely, and
they all share that process's memory layout and that minute's machine. A second process can differ by more than all of
them together: on the virtual machine used here, some ran at half speed from start to finish. So the confidence
intervals resample whole rounds first and calls within a round second, and the headline size got nine rounds, not three.

**Be suspicious of round numbers, above all in binary.** A grid of 1024 × 1024 looks like a natural choice. On the Intel
machine used here it is the worst one: the two arrays of a stencil end up 8 MiB and a few bytes apart in memory, the processor
mistakes reads from one for reads of what it has just written to the other, and code that needs 40 ms on a 1000 × 1000 grid needs four
times as long. This almost put a false claim about DOCC into this repository. [The notes](NOTES.md#the-wrong-culprit) tell the story.

*To read next:* Hoefler and Belli (2015) for twelve short rules on reporting performance; Kalibera and Jones (2013) on
choosing what to repeat; Mytkowicz et al. (2009), who show that something as innocent as the size of the environment variables can
move data around in memory and change the verdict on whether `-O3` helps.

## 8. A route through the code

1. `repro/issue_01_loop_carried_scalar.py`, to see a finding at its smallest.
2. `dbench/kernels/hawkes.py`, one formula written three ways.
3. `dbench/worker.py`, the life of a single measurement: build, call, check, and only then time.
4. `dbench/orchestrator.py`, how crashes and hangs become rows in a table.
5. `dbench/analysis.py`, from raw samples to a speedup with an interval.
6. `dbench/plotting.py`, whose first comment says what the figures refuse to draw.
7. `NOTES.md`, for the wrong turns.

---

## References

- Agarwal S, Snavely N, Seitz SM, Szeliski R (2010). Bundle Adjustment in the Large. *ECCV 2010*, 29–42. [doi:10.1007/978-3-642-15552-9_3](https://doi.org/10.1007/978-3-642-15552-9_3). Data: <https://grail.cs.washington.edu/projects/bal/>
- Ben-Nun T, de Fine Licht J, Ziogas AN, Schneider T, Hoefler T (2019). Stateful Dataflow Multigraphs: A Data-Centric Model for Performance Portability on Heterogeneous Architectures. *SC '19*. [doi:10.1145/3295500.3356173](https://doi.org/10.1145/3295500.3356173), arXiv:1902.10345
- Goldberg D (1991). What every computer scientist should know about floating-point arithmetic. *ACM Computing Surveys* 23(1):5–48. [doi:10.1145/103162.103163](https://doi.org/10.1145/103162.103163)
- Hawkes AG (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika* 58(1):83–90. [doi:10.1093/biomet/58.1.83](https://doi.org/10.1093/biomet/58.1.83)
- Hoefler T, Belli R (2015). Scientific benchmarking of parallel computing systems: twelve ways to tell the masses when reporting performance results. *SC '15*. [doi:10.1145/2807591.2807644](https://doi.org/10.1145/2807591.2807644)
- Islam S, Moghimi A, Bruhns I, Krebbel M, Gulmezoglu B, Eisenbarth T, Sunar B (2019). SPOILER: Speculative Load Hazards Boost Rowhammer and Cache Attacks. *28th USENIX Security Symposium*, 621–637. [arXiv:1903.00446](https://arxiv.org/abs/1903.00446)
- Kalibera T, Jones R (2013). Rigorous benchmarking in reasonable time. *ISMM '13*, 63–74. [doi:10.1145/2464157.2464160](https://doi.org/10.1145/2464157.2464160)
- Lam SK, Pitrou A, Seibert S (2015). Numba: a LLVM-based Python JIT compiler. *LLVM-HPC '15*. [doi:10.1145/2833157.2833162](https://doi.org/10.1145/2833157.2833162)
- Mytkowicz T, Diwan A, Hauswirth M, Sweeney PF (2009). Producing wrong data without doing anything obviously wrong! *ACM SIGPLAN Notices* 44(3):265–276 (ASPLOS '09). [doi:10.1145/1508284.1508275](https://doi.org/10.1145/1508284.1508275)
- Ogata Y (1981). On Lewis' simulation method for point processes. *IEEE Transactions on Information Theory* 27(1):23–31. [doi:10.1109/TIT.1981.1056305](https://doi.org/10.1109/TIT.1981.1056305)
- Ozaki T (1979). Maximum likelihood estimation of Hawkes' self-exciting point processes. *Annals of the Institute of Statistical Mathematics* 31(1):145–155. [doi:10.1007/BF02480272](https://doi.org/10.1007/BF02480272)
- Trümper L, Ben-Nun T, Schaad P, Calotoiu A, Hoefler T (2023). Performance Embeddings: A Similarity-Based Transfer Tuning Approach to Performance Optimization. *ICS '23*, 50–62. [doi:10.1145/3577193.3593714](https://doi.org/10.1145/3577193.3593714), arXiv:2303.08142
- Trümper L, Schaad P, Ates B, Calotoiu A, Copik M, Hoefler T (2024). A Priori Loop Nest Normalization: Automatic Loop Scheduling in Complex Applications. [arXiv:2412.20179](https://arxiv.org/abs/2412.20179)
- Wegman MN, Zadeck FK (1991). Constant propagation with conditional branches. *ACM Transactions on Programming Languages and Systems* 13(2):181–210. [doi:10.1145/103135.103136](https://doi.org/10.1145/103135.103136)
- Ziogas AN, Schneider T, Ben-Nun T, Calotoiu A, De Matteis T, de Fine Licht J, Lavarini L, Hoefler T (2021). Productivity, Portability, Performance: Data-Centric Python. *SC '21*. [doi:10.1145/3458817.3476176](https://doi.org/10.1145/3458817.3476176), arXiv:2107.00555
