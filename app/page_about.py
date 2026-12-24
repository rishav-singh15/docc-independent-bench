import json

import streamlit as st

from dbench.analysis import describe_run

from . import data_access as data


def render():
    st.title("About and limits")
    env, manifest = data.read_json("env.json"), data.read_json("run_manifest.json")
    st.markdown(f"""
Rishav Singh built this to answer a question the public numbers do not: if you hand DOCC ordinary scientific Python, do you get
the right answer, and how fast? It is independent work and is not affiliated with Daisytuner.

**What these numbers cannot tell you**

- **One machine, one version.** A {env.get('cores')}-core virtual machine ({env.get('cpu_model')}) and docc-compiler {env.get('packages', {}).get('docc-compiler')}.
  Two cores say little about parallel scaling.
- **DOCC ran offline.** Its transfer tuning looks up optimisations in Daisytuner's database and needs an access token. That is the
  part of the product meant to make kernels faster over time, and it is not measured here.
- **Only the Python frontend, only the CPU.** No C/C++ or PyTorch frontends, no CUDA, no ROCm.
- **The author picked the kernels.** Four of the ten are Hawkes likelihoods, the shape of loop that triggers the bug, and one of
  those is in the suite because an early probe had already shown it going wrong. The share of wrong results here is not an
  estimate of how often DOCC goes wrong in general.
- **Floating-point rules differ.** DOCC always lets clang reorder sums and fuse multiply-adds. Default Numba and plain C do not, so
  the fair rivals are Numba with `fastmath` and C with `-ffast-math`.
- **The published paper is not contradicted.** *A Priori Loop Nest Normalization* (arXiv:2412.20179) reports average speedups over
  NumPy, Numba and DaCe on other benchmarks, other hardware and with tuning. These runs neither confirm nor refute it.
""")
    if manifest:
        st.subheader("The run")
        st.markdown(describe_run(manifest) + ".")
        for r in manifest.get("reductions", []):
            st.markdown(f"- To stay inside the time budget: {r['step']}.")
    with st.expander("Full environment record"):
        st.code(json.dumps(env, indent=1), language="json")
