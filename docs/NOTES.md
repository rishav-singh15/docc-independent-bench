# Lab notes

What was tried, in order, with the wrong turns left in. The polished version is the [README](../README.md); this is how it got there.

## The starting list

The project began with five suspicions from an early probe of DOCC 0.9.0. It is satisfying to see how they aged.

| Suspicion | What became of it |
|---|---|
| A Hawkes likelihood comes out as −693.07 instead of −308.88 | Reproduced to the last printed digit. [Issue 1](../ISSUES_FOUND.md#issue-1-a-value-carried-between-iterations-is-replaced-by-its-starting-constant). |
| Returning a tuple breaks the second element | The number is wrong, the explanation was too. Same bug as above; tuples are innocent. |
| A missing compiler aborts Python | Reproduced, and it is wider than that. [Issue 7](../ISSUES_FOUND.md#issue-7-a-failed-compile-kills-the-python-process). |
| Linking needs OpenBLAS and libomp, unmentioned | Reproduced by uninstalling them. [Issue 10](../ISSUES_FOUND.md#issue-10-the-linux-install-guide-leaves-out-two-libraries). |
| The documentation disagrees with itself about clang, and hides an environment variable | Not true for 0.9.0. Dropped. |

Two of the five descriptions were wrong in some way. All of them would have sounded fine in a bug report.

## A bug with two faces

The tuple case returned 0.305 where 32.745 was expected. That number looks like noise until you square the last element of the input: 0.30518891…, digit for digit. So the
second sum was not garbage. It was the final term on its own, as if the total were wiped at the start of every iteration.

The Hawkes case had the same shape: the generated C++ subtracted `0.0` where it should have subtracted the previous event time. Dumping DOCC's intermediate stages showed
the right program going into the simplifier and the wrong one coming out. From there it was a matter of reading one C++ file of under 300 lines. The
[reading guide](READING.md#1-follow-one-bug-through-a-compiler) walks through it.

To learn when it bites, 23 small loops were compared with plain Python (`repro/loop_shapes.py`). On 0.9.0 a lone sum of squares is fine, but a sum *and* a sum of squares in the
same loop is not. A running maximum is fine, a one-pass variance is not. The pattern only makes sense once you know that the pass looks at blocks, and that earlier passes decide
what ends up in a block.

Two of those 23 loops failed for reasons of their own, which is how [issue 4](../ISSUES_FOUND.md#issue-4-a-sum-that-starts-from-0-stays-an-integer) and
[issue 5](../ISSUES_FOUND.md#issue-5-a-b--b-a-gives-both-names-the-same-value) were found.

## A good theory, killed by one command

DOCC passes `-fassociative-math` to clang but not `-fno-trapping-math`. GCC ignores the first without the second, and says so: *"'-fassociative-math' disabled; other options take
precedence"*. If clang did the same, DOCC's sums would never be vectorised, users would be losing a factor of several, and nobody would have noticed. A lovely finding.

It took one command to check, and it is false. Clang accepts the flag, and reports the test loop vectorised eight wide and interleaved four times. The theory is recorded here as a
reminder of how convincing it sounded.

## Which clang?

DOCC asks for clang 21. Ubuntu 24.04 stops at 20, and the LLVM package server was out of reach. The plan had been to use an older compiler and apologise for it. But LLVM also
publishes its releases as archives, 2 GB each, of which only the compiler is needed, so the published numbers use clang 21.1.8 after all. That archive contains no OpenMP
runtime, so Ubuntu's `libomp` 20.1.2 fills in.

With four clangs on one machine there was an obvious question to ask. Versions 18, 19, 20 and 21 all return the same wrong Hawkes number, as they should if the damage is done
before clang starts. Their speeds agree too: over the ten kernels that come out right, the four are within 4% of each other on average (`results/extras.json`).

## The option that did nothing

The loop version of matrix multiplication was several times slower with `target="sequential"` than with no optimisation at all. The generated code explained it: the loop order had
changed from `i-k-j` to `i-j-k`. DOCC has a switch for the stage that does this, so a short script tried each option in turn.

<!-- OPTIONS:START -->
| Loop matmul, ms | All three in one script | One process each |
| --- | ---: | ---: |
| `none` | 86.9 | 85.6 |
| `sequential` | 348 | 422 |
| `sequential`, `normalize=False` | 356 | 32.5 |
<!-- OPTIONS:END -->

In that script, turning normalisation off changed nothing. The generated code said otherwise: it had the good loop order and should have been fast.

When a file and a stopwatch disagree, one of them is not looking at what you think. Here it was the stopwatch. DOCC had compiled the new version into the same folder as the old
one, under the same name, and the system's loader handed back the copy it already had. The script was timing the first program over and over. Run in a process of its own, the
same option made the kernel fast.

That is [issue 2](../ISSUES_FOUND.md#issue-2-two-functions-with-the-same-name-run-the-same-machine-code), and it is worse than a confusing benchmark. Two *different* functions
with the same name collide in the same way, and the second returns the first one's answers.

The benchmark itself was never affected, thanks to a rule adopted for duller reasons: one process per measurement.

## Why would a pass called stride minimisation maximise strides?

This was the most enjoyable one. The normal form that DOCC aims for is described in a paper by its founder and colleagues, and the paper's rule is clear: among the legal loop
orders, take the one with the smallest strides. For this kernel that is `i-k-j`, which is what the source already had.

The pass judges a loop variable by *which subscript* it appears in. That is a fine rule for `B[k, j]`. But the arrays are flattened earlier in the pipeline, so what the pass sees is
`B[j + k*_s0]`: one subscript with both variables in it. To check that this is the whole story, the rule was rewritten in Python and fed both spellings. Flattened, it picks `i-j-k`.
In two dimensions, it picks `i-k-j`. The rule is right; it is being shown the wrong picture. (`repro/explain_issue_08.py`)

## Two threads, slower than one

The thread-scaling runs had a row that made no sense. The stencil written with slices was about five times slower with `target="openmp"` than with `target="sequential"`, *on the same single
thread*. Threads could not be the reason; the code had to be different.

It was. The loops over `i` and `j` had been merged into one long loop, and every element began by working out its own `i` and `j` with a division and a remainder. On a GPU, with
thousands of threads to feed, merging loops is the right thing to do, and the CUDA and ROCm targets use the same pass. On a CPU with two cores it costs the vector instructions and
buys nothing. That became [issue 9](../ISSUES_FOUND.md#issue-9-the-openmp-target-pays-a-division-for-every-element).

## Where does a threefold lead come from?

The FIR filter bank was one of DOCC's best results against Numba. A lead like that deserves the same suspicion as a loss. The output had been verified, so no work was being skipped. What
was different, then? The way to find out is to change one thing at a time:

<!-- FIR:START -->
| FIR bank, one thread, size M | ms |
| --- | ---: |
| gcc -O3 -ffast-math | 99.7 |
| gcc, 512-bit vectors | 80.8 |
| clang -O3 -ffast-math | 69.8 |
| clang with DOCC's flags | 66.6 |
| Numba fastmath | 202 |
| Numba fastmath, unsigned index | 69.1 |
| DOCC sequential | 65.6 |

Two things stand out. The same C runs much faster through clang than through gcc, so part of DOCC's lead over the C baseline is simply clang. And Numba catches up once its index is
unsigned. In Python `x[-1]` means the last element, so Numba has to test every index for a negative value. It still vectorises the loop, but it can no longer load eight neighbours of `x` at once. It
has to collect them with gather instructions, which are slow: the machine code contains 5 of them, and none once the index is unsigned.
<!-- FIR:END -->

DOCC skips the test. It is fast here for the same reason that it is wrong in [issue 3](../ISSUES_FOUND.md#issue-3-a-computed-negative-index-leaves-the-array).

(An earlier version of this page said that the test keeps the loop from being vectorised. It sounded right, and nobody had looked at the machine code.)

## The wrong culprit

This is the one that nearly went wrong.

On `main`, a simple stencil took about 25 ms per sweep instead of 4. The generated code differed in one line, a pragma that forbids clang to vectorise the loop. The cause seemed obvious, and
the paragraph that blamed it was already written.

Then came the script that was supposed to prove it, by compiling the generated code twice, with the pragma and without. Both versions were fast. Something else had to be involved, and the
obvious candidates dropped out one after the other:

1. *Different compiler flags?* The commands were logged and repeated by hand. The object files were identical to the last byte.
2. *Something in DOCC's Python wrapper?* Calling the library directly was just as slow.
3. *Something DOCC does to the process?* The code was slow even before DOCC had been imported.
4. *The two arrays sitting 16 bytes apart modulo 4096, a textbook trap?* With that offset set by hand, the loop was fast.

What remained was the full distance between the arrays. NumPy had put them right behind each other: one grid's worth of bytes, plus 16. Here is the same sweep over the same two 1024 × 1024 grids,
with nothing changed but the gap between them. DOCC's `none` target stands in for `main`, since it does not vectorise either:

<!-- DISTANCE:START -->
| Gap between the two arrays | `none` (ms) | `sequential` (ms) | `none`, huge pages off (ms) |
| --- | ---: | ---: | ---: |
| 16 bytes | 8.0 | 0.92 | 0.93 |
| 32 bytes | 2.7 | 0.86 | 0.86 |
| 64 bytes | 1.2 | 1.0 | 0.85 |
| 256 bytes | 0.90 | 0.79 | 0.84 |
| 4 KiB and 16 bytes | 0.87 | 0.72 | 0.84 |
| 64 KiB and 16 bytes | 0.76 | 0.72 | 0.92 |
| 512 KiB and 16 bytes | 0.78 | 0.71 | 0.90 |
| 1 MiB and 16 bytes | 7.3 | 0.96 | 0.91 |
<!-- DISTANCE:END -->

The slow case comes back whenever the two arrays are a whole number of mebibytes apart, give or take a few bytes. A likely reason is documented, in an unexpected place. Before an Intel processor lets a
load overtake an earlier store, it checks whether the two might touch the same address, and it compares only part of the address to do so. A paper about attacks that exploit this,
[SPOILER](https://arxiv.org/abs/1903.00446), describes exactly such false matches at distances of 1 MB. (Its authors did not see them on the AMD and ARM processors they tried.) A stencil reads `A` right next to where it has just
written `B`, so it can run into a false match at every step. Wide vectors mean fewer and larger accesses, and suffer less. So the pragma did play a part, only a stranger one than it seemed: it leaves scalar
code, and scalar code is what falls into the trap.

The last column is a test of that explanation. The comparison in the paper is between *physical* addresses. NumPy asks for huge pages, inside which physical and virtual addresses run in step. With
`NUMPY_MADVISE_HUGEPAGE=0` the grids are scattered over small pages, the physical distances become random, and the slow case should vanish. It does.

Two neighbouring grids are a whole number of mebibytes apart whenever their side is a power of two from 512 up, because 512 × 512 doubles are 2 MiB. Few people would pick 1000 over 1024 for a benchmark
grid. Perhaps they should.

The embarrassing part is that this benchmark had picked 1024 as well. So the stencil and matrix rows were measured again, with sides of 1000 and 500. The
[README](../README.md#two-percent-smaller) shows what that did to the table.

## A machine that sometimes runs at half speed

Three rounds were planned, and three were run. Then the rounds were compared with each other. Here and there one of them had taken twice as long as the other two, from the first call
to the last. Nothing else was running. The slow processes were spread over all kernels, including the Hawkes loops, which hardly touch memory, so this time the layout of the arrays was not
to blame. This is a virtual machine, and its neighbours cannot be seen from inside.

<!-- NOISE:START -->
Of the 1,195 one-thread measurements at size M, 6% took more than one and a half times as long as the fastest of their kind. In the worst round it was 16%.
<!-- NOISE:END -->

A median of three rounds survives one such accident, but not two, and across several hundred rows two will meet somewhere. So the headline size got six more rounds, and the thread-scaling rows
and the curves against problem size four. It is also the reason why the confidence intervals resample whole rounds. The calls inside one process agree with each other beautifully, also when all of them are slow.

## A test that passed for the wrong reason

The first version of the script for issue 7 reported that the problem was gone. It started a child process with `python -c`, expected the child to die, and saw it catch an
exception instead.

The exception was an `OSError`. DOCC reads a function's source file, and a program passed on the command line has none, so the child stopped long before reaching the compiler. The
check had only asked whether *something* was caught. Both were fixed: the child is a real file now, and the script insists on the exception it expects.

## Is it still broken today?

A release from November says little about the code in December, and the project's bug template asks for a check on `main`. So `main` was built from source.

- All ten scripts still report their issue there, but not all in the same way. For issue 1, the two-sums form is now right and the `prev` form is still wrong. Of the three failing
  benchmark kernels, two are right on `main` and one is wrong, with a different wrong number than before.
- That looked like a bug on its way out, until the 23 small loops were run again. A running maximum, fine on 0.9.0, is wrong on `main`: it returns the last positive value. The
  pass that causes all this handles loops exactly as it did. What changed is upstream of it, in which reads and writes share a block. The bug has moved, not shrunk.
- With the suggested fix applied to `main`, all 13 kernel variants are right on all three CPU targets, and DOCC's own Python tests give the same result as without it.
- Two things are new on `main`, and both make correct code slower: sums of products are written as calls to `fma`, and parallel loops are no longer vectorised. They are written up as
  [questions](../ISSUES_FOUND.md#two-questions-about-main), since the second is clearly intended.

*A side effect that may be useful to the DOCC developers:* in the two source files profiled, about 90% of the compile time went into clang's front end, most of it on headers. Adding
`target_precompile_headers` for five common headers to `sdfg/CMakeLists.txt` and `opt/CMakeLists.txt` raised the build rate on this two-core machine from about 8 files a minute to about 66.

## Smaller puzzles

**A Jacobian that was 4.5% off.** The finite-difference check of the bundle-adjustment Jacobian was off by that much at its worst, in the columns for the lens parameters. Those entries are
tiny, and the difference of two nearly equal pixel coordinates has few digits left. The projection is linear in those parameters, so a step ten thousand times larger is still exact, and
with it the disagreement vanished.

**A negative index with a minus sign in front.** The parser adds the array's length when the *text* of an index starts with a minus sign. That suggested a second bug, the mirror image of
the first: `x[-i + n - 1]` is a perfectly good positive index that starts with a minus sign, so it ought to be pushed off the far end of the array. It is not. By the time the check runs, the
index has been computed into a temporary, and what the check sees is the temporary's name. The prediction failed, but finding out why explained the real bug: for the same reason,
`x[-i - 1]` is never wrapped either.

**Where 60 microseconds go.** Calling a decorated function that does almost nothing takes about 60 µs. DOCC checks its cache of compiled functions only after it has looked up the source file and hashed a folder name,
neither of which it needs when the cache has the answer. Moving that check a few lines up, in a quick experiment, took off about 20 µs. For the developers, that may be the cheapest speedup in this repository.

**A file called `coverage.py`.** A scratch script with that name broke Numba, which tries to import the real one. Nothing to do with DOCC.

## What the numbers say

For somebody wondering whether to try DOCC 0.9.0 on their own scientific Python:

- **Where the answer is right, the speed is good.** On average it is level with Numba, it is far better on array slices, and it compiles faster in every row of the table.
- **Check the answer.** A loop that carries values from one step to the next can come back wrong without a sound. So can an index that goes negative, a sum that starts from `0`, and a tuple swap.
- **The stopwatch does not explain itself.** Hardly any of the large differences came from one compiler being cleverer than another. One came from a test for negative indices, one from the choice
  between gcc and clang, one from a flattened subscript, one from a division, and one from how far apart two arrays lay in memory. Each of them looked like something else at first.

## Open questions

- **What does transfer tuning add?** It is the heart of DOCC's pitch and needs an access token. The harness would run unchanged with one more column.
- **How does DaCe do on the same kernels?** It shares DOCC's intermediate representation, which would make it an interesting control.
- **Does the C/C++ frontend share issue 1?** The pass sits in the common core, so it is worth checking.
- **What happens on more than two cores?** Nothing here can say.
