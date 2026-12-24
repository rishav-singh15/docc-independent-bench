import streamlit as st

from . import data_access as data


def render():
    head, env = data.read_json("headline.json"), data.read_json("env.json")
    st.title("DOCC in the wild")
    st.caption("An independent, correctness-first CPU benchmark. Not affiliated with Daisytuner.")
    if not head:
        data.summary()                      # explains what to run, then stops
    vs = head["speedup_docc_seq_vs"]
    tiles = st.columns(4)
    tiles[0].metric("Kernel variants correct", f"{head['correct']['docc_seq']} of {head['n_variants']}", border=True,
                    help="DOCC's sequential target on the original sources, compared with an independent reference before any timing.")
    if "numba_fast" in vs:
        tiles[1].metric("Speed vs Numba fastmath", f"{vs['numba_fast']['geomean']:.2f}×", border=True,
                        help=f"Geometric mean over {vs['numba_fast']['n_kernels']} verified variants, one thread, size {head['size']}. Above 1 means DOCC is faster.")
        tiles[2].metric("Speed vs default Numba", f"{vs['numba']['geomean']:.2f}×", border=True,
                        help="Default Numba keeps strict floating-point order; DOCC does not, so this comparison flatters DOCC on reductions.")
    c = head["compile_s"].get("docc_seq")
    if c:
        tiles[3].metric("Cold compile", f"{c['median']:.2f} s", border=True, help=f"Median over kernels; range {c['min']:.2f} to {c['max']:.2f} s.")
    st.markdown(head["text"])

    figure = data.FIGURES_DIR / "headline_speedup_vs_numba.png"
    left, right = st.columns([3, 2], gap="large")
    with left:
        if figure.exists():
            st.image(str(figure), width="stretch", alt="Single-thread speed of DOCC, C, default Numba and NumPy relative to Numba with fastmath, per kernel.")
        st.subheader("Where it ran")
        pk = env.get("packages", {})
        st.markdown(
            f"| | |\n|---|---|\n"
            f"| CPU | {env.get('cpu_model')}, {env.get('cores')} cores, AVX-512: {'yes' if env.get('avx512') else 'no'} |\n"
            f"| DOCC | docc-compiler {pk.get('docc-compiler')}, remote tuning {env.get('docc_remote_tuning')} |\n"
            f"| DOCC's C++ compiler | {(env.get('docc_backend_compiler_version') or '').split(' (')[0]} |\n"
            f"| Numba | {pk.get('numba')}, llvmlite {pk.get('llvmlite')} |\n"
            f"| C compiler | {env.get('gcc')} |\n"
            f"| Python | {env.get('python')}, NumPy {pk.get('numpy')} |"
        )
    with right:
        st.subheader("How it was measured")
        st.markdown(
            "- One measurement per fresh process, with an empty compiler cache.\n"
            "- Every output is checked against a reference **before** it is timed. A wrong answer never becomes a speed.\n"
            "- At least 20 repeats and half a second of samples, reported as medians.\n"
            "- Nine rounds at the size shown here and at least three elsewhere, each in a new random order on an otherwise idle machine.\n"
            "- Intervals resample rounds first and repeats second, because processes differ more than calls do."
        )
        st.subheader("Where to look next")
        st.markdown(
            "- **Explorer** has every kernel at every size and thread count.\n"
            "- **Correctness** opens up the wrong results: the smallest program that shows them, next to the C++ that DOCC generated.\n"
            "- **Issues** has ten findings with causes, workarounds and scripts.\n"
            "- The README explains the large differences, and why a grid of 1024 × 1024 is an unlucky choice."
        )
