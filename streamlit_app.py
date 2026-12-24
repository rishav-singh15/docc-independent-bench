"""DOCC in the wild: a reader for the benchmark results. Run with `streamlit run streamlit_app.py`."""

import streamlit as st

from app import page_about, page_code, page_compile, page_correctness, page_explorer, page_issues, page_overview

st.set_page_config(page_title="DOCC in the wild", page_icon=":material/speed:", layout="wide")

st.navigation([
    st.Page(page_overview.render, title="Overview", icon=":material/home:", url_path="overview", default=True),
    st.Page(page_explorer.render, title="Explorer", icon=":material/bar_chart:", url_path="explorer"),
    st.Page(page_compile.render, title="Compile cost", icon=":material/timer:", url_path="compile-cost"),
    st.Page(page_correctness.render, title="Correctness", icon=":material/fact_check:", url_path="correctness"),
    st.Page(page_issues.render, title="Issues", icon=":material/bug_report:", url_path="issues"),
    st.Page(page_code.render, title="Code", icon=":material/code:", url_path="code"),
    st.Page(page_about.render, title="About and limits", icon=":material/info:", url_path="about"),
]).run()
