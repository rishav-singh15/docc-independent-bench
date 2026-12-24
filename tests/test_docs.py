"""The documents must agree with the results and with each other."""

import re
import subprocess
import sys

import pytest

from dbench import REPO_ROOT, RESULTS_DIR

sys.path.insert(0, str(REPO_ROOT / "scripts"))
DOCS = [p for p in REPO_ROOT.rglob("*.md") if not {"build", ".venv", "node_modules", ".pytest_cache"} & set(p.relative_to(REPO_ROOT).parts)]


@pytest.mark.skipif(not (RESULTS_DIR / "summary.csv").exists(), reason="no results/ yet")
def test_generated_blocks_are_current():
    import make_figures

    for name in make_figures.DOCS:
        text = (REPO_ROOT / name).read_text()
        if make_figures.render(text, make_figures.Results(RESULTS_DIR)) != text:
            pytest.fail(f"the numbers in {name} are not the ones in results/: run `make figures`", pytrace=False)


def test_running_the_repros_leaves_the_published_record_alone():
    record = RESULTS_DIR / "repros.json"
    before = record.read_bytes()
    r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "run_repros.py"), "--only", "no_such_script"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert record.read_bytes() == before


@pytest.mark.parametrize("value, n, text", [(4.7, 3, "4.70"), (41.79, 3, "41.8"), (150.6, 3, "151"), (2958.0, 3, "2,960"), (0.1368, 2, "0.14"), (8.03, 2, "8.0"), (9.996, 3, "10.0")])
def test_numbers_are_printed_with_significant_digits(value, n, text):
    from make_figures import digits

    assert digits(value, n) == text


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_no_placeholders_and_no_broken_links(doc):
    text = doc.read_text()
    assert not re.findall(r"\b[A-Z][A-Z0-9]*_(?:PROSE|TABLE|NUMBERS|MIRROR|NOTE|SPEED)\b(?!:)|TODO|TBD|XXX", text)
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        path = target.split("#")[0]
        assert (doc.parent / path).exists(), f"{doc.name} links to {target}"


def test_anchors_in_the_documents_exist():
    def slugs(text):
        for heading in re.findall(r"^#{1,6} (.+)$", text, flags=re.M):
            yield re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")

    for doc in DOCS:
        text = doc.read_text()
        for path, anchor in re.findall(r"\]\(([^)\s#]*)#([^)\s]+)\)", text):
            if path.startswith("http"):
                continue
            other = (doc.parent / path).read_text() if path else text
            assert anchor in set(slugs(other)), f"{doc.name}: #{anchor}"


def test_tables_are_well_formed():
    """Every row of a table has as many cells as its header, and the separator line appears once."""
    for doc in DOCS:
        for block in re.findall(r"(?:^\|.*\n)+", re.sub(r"```.*?```", "", doc.read_text(), flags=re.S), flags=re.M):
            rows = [re.sub(r"`[^`]*`", "", line).strip().strip("|").split("|") for line in block.splitlines()]
            assert len({len(r) for r in rows}) == 1, f"{doc.name}: {block[:80]}"
            assert [set("".join(r)) <= set(" -:") and "-" in "".join(r) for r in rows].count(True) == 1, f"{doc.name}: {block[:80]}"


def test_every_repro_is_documented_and_every_issue_has_one():
    issues, guide = (REPO_ROOT / "ISSUES_FOUND.md").read_text(), (REPO_ROOT / "repro" / "README.md").read_text()
    scripts = sorted((REPO_ROOT / "repro").glob("issue_*.py"))
    for script in scripts:
        assert script.name in issues and script.name in guide
    assert len(re.findall(r"^## Issue \d+:", issues, flags=re.M)) == len(scripts)
