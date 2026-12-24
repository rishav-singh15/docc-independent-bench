import re

import streamlit as st

from . import data_access as data

# Fill this in as the drafts are filed: {1: "https://github.com/daisytuner/docc/issues/<number>"}
FILED: dict[int, str] = {}


def render():
    st.title("Issues found")
    text = data.read_text("ISSUES_FOUND.md")
    if not text:
        st.info("ISSUES_FOUND.md is missing.")
        return
    text = re.sub(r"<!--.*?-->", "", text)
    text = re.sub(r"\[([^\]]+)\]\((?!https?:|#)[^)]+\)", r"\1", text)      # links into the repository lead nowhere from here
    record = data.read_json("repros.json")
    names = {"docc-compiler 0.9.0": "0.9.0", "main @ ab87b0c (2026-12-23)": "main", "main @ ab87b0c + suggested fix": "main + fix"}
    rows = []
    # | [n](#anchor) | what happens | kind | 0.9.0 | main | way around it |
    for n, what, kind, workaround in re.findall(r"^\| \[(\d+)\]\([^)]*\) \| (.+?) \| (.+?) \| .+? \| .+? \| (.+?) \|$", text, flags=re.M):
        row = {"Issue": int(n), "What happens": what.replace("`", ""), "Kind": kind}
        for label, r in record.items():
            hit = next((v for k, v in r.get("results", {}).items() if k.startswith(f"issue_{int(n):02d}_")), None)
            row[names.get(label, label)] = {"present": "still there", "gone": "fixed"}.get(hit["status"], hit["status"]) if hit else "–"
        row |= {"Filed": FILED.get(int(n), "no"), "Way around it": workaround.replace("`", "")}
        rows.append(row)
    text = re.sub(r"^\| .*\n|^\|---.*\n", "", text[: text.index("\n---\n")], flags=re.M) + text[text.index("\n---\n"):]     # the table above replaces this one
    st.dataframe(rows, hide_index=True)
    st.caption("The version columns come from running the scripts in repro/. 'Filed' turns into a link once a draft has been reported at "
               "https://github.com/daisytuner/docc/issues.")
    st.divider()
    st.markdown(re.sub(r"^# .+\n", "", text, count=1))
    st.divider()
    st.subheader("Repro scripts")
    for path in sorted((data.FIGURES_DIR.parent / "repro").glob("issue_*.py")):
        with st.expander(path.name):
            st.code(path.read_text(), language="python")
