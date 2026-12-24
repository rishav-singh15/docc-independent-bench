# Data

Nothing needs to be downloaded. Every input is generated from a seed, except one real bundle-adjustment problem that
is fetched if the network allows it.

| Input | Where it comes from | Kernels |
|---|---|---|
| Hawkes events | Simulated by Ogata's thinning, seed 0, after throwing away 10,000 burn-in events. One scale: μ = 1, α = 0.6, β = 2. Four scales: μ = 1, α = (0.2, 0.15, 0.1, 0.1), β = (10, 1, 0.1, 0.01). | K1, K2 |
| Synthetic bundle adjustment | Cameras on a sphere of radius 10 looking at a unit ball of points, four views per point, half a pixel of noise. | K3 |
| Ladybug (`problem-49-7776-pre`) | [Bundle Adjustment in the Large](https://grail.cs.washington.edu/projects/bal/): 49 cameras, 7,776 points, 31,843 observations. | K3 |
| Grids, matrices, signals | `numpy.random.default_rng(0)`; the filters are windowed-sinc band-passes. | K4, K5, K6 |

Two folders appear when you run things, and git ignores both:

- `data/cache/` holds the generated arrays and the reference outputs, so that every worker process reads the same bytes.
  Delete it and it comes back.
- `data/raw/` holds downloads. If the Ladybug file cannot be fetched, put `problem-49-7776-pre.txt.bz2` into
  `data/raw/bal/` yourself. Without it the benchmark skips that size and says so.

**Your own events.** Put event times into `data/raw/events.csv`, one column named `t`, in seconds and strictly increasing.
The Hawkes kernels then gain a size called `real`, which `configs/default.yaml` already asks for.
