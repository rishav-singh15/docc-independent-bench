# Common tasks. `make smoke` is the two-minute check that everything works on this machine.
PYTHON ?= python
SHELL  := /bin/bash
RUN    := [ -f .docc_env ] && source .docc_env; $(PYTHON)

.PHONY: setup-sys smoke test test-slow bench quick analyse extras figures app repro package clean

setup-sys:          ## gcc, OpenBLAS, OpenMP and clang (needs sudo)
	bash scripts/setup_system.sh
smoke:              ## every kernel and implementation once, at tiny sizes
	$(RUN) scripts/run_bench.py --config configs/tiny.yaml
test:               ## the default test suite
	$(RUN) -m pytest -q -m "not slow"
test-slow:
	$(RUN) -m pytest -q -m slow
quick:              ## sizes S and M, one thread
	$(RUN) scripts/run_bench.py --config configs/quick.yaml --output-dir results/quick
bench:              ## the published run, about three hours; leave the machine alone while it works
	$(RUN) scripts/run_bench.py --config configs/default.yaml
analyse:            ## tables from raw timings
	$(RUN) -m dbench.analysis
extras:             ## call overhead, DOCC's options in one script, the FIR lead, four clang versions
	$(RUN) scripts/measure_extras.py
figures:            ## figures, and the generated blocks in the documents
	$(RUN) scripts/make_figures.py --all --docs
app:
	streamlit run streamlit_app.py
repro:              ## the minimal programs behind ISSUES_FOUND.md; prints, and leaves results/ alone
	$(RUN) scripts/run_repros.py
package:
	$(PYTHON) scripts/package.py
clean:
	rm -rf build data/cache .pytest_cache
