# Standard commands for this project. Run `make` (or `make help`) to list them.
# Everything runs from the project root. The package needs only the standard library; these targets also need the
# dev tools in requirements-dev.txt (`make setup`).

PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

# (governance targets: gov-check, gov-evaluate)
.PHONY: gov-check gov-evaluate gov-docs gov-dashboard report help setup test lint typecheck coverage check demo demo-agent demo-story evaluate mutate mutate-auto golden calibrate

help:  ## list the commands
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/^([a-z-]+):.*## (.*)/  make \1\t\2/'

setup:  ## create .venv and install the dev tools (coverage, pyflakes, mypy)
	python3 -m venv .venv
	.venv/bin/pip install -r requirements-dev.txt

test:  ## run the whole test suite (~10 s)
	$(PY) -m unittest discover

lint:  ## pyflakes on the package and the tests: must report nothing
	$(PY) -m pyflakes iso8583_agent tests examples

typecheck:  ## mypy on the package: must report no issues
	$(PY) -m mypy iso8583_agent --ignore-missing-imports

coverage:  ## run the tests with branch coverage; fails below 100 percent
	$(PY) -m coverage run --branch --source=iso8583_agent -m unittest discover
	$(PY) -m coverage report --fail-under=100

check: lint typecheck coverage  ## everything that must pass before work counts as done (~1 min)

demo:  ## diagnose two sample failures end to end (rules + naive Bayes only)
	$(PY) examples/diagnose_one.py

demo-agent:  ## run the whole agent on five synthetic failures and narrate what it did
	$(PY) examples/demo_agent.py

demo-story:  ## scripted four-act walkthrough: one full loop, the approval gate, learning an unseen code, one engineer label
	$(PY) examples/demo_story.py

evaluate:  ## the full evaluation (A/B/C/learner, both worlds, fresh seeds); writes results/ (~2 min). Add ARGS=--quick for a 5 s run
	$(PY) -m iso8583_agent.evaluate $(ARGS)

mutate:  ## plant ~120 deliberate bugs one at a time; every one must be caught (~4 min)
	$(PY) tests/mutation_check.py

mutate-auto:  ## automatic mutation of a slice of the sites: make mutate-auto START=0 END=130 (~4 min per 130)
	$(PY) tests/automut.py $(START) $(END)

golden:  ## regenerate tests/golden/*.json. ONLY after a deliberate belief change; review the diff
	$(PY) tests/update_golden.py

calibrate:  ## re-choose the confidence and novelty thresholds from DEV data; writes tests/golden/calibration.json (~5 s)
	$(PY) tests/calibrate.py

gov-check:  ## governance package: lint, type check and its tests with 100% branch coverage (~40 s; screenshots.py needs Chrome and is left out)
	$(PY) -m pyflakes governance tests/test_gov_*.py
	$(PY) -m mypy governance --ignore-missing-imports
	$(PY) -m coverage run --branch --source=governance --omit=governance/screenshots.py -m unittest tests.test_gov_audit tests.test_gov_controls tests.test_gov_learning tests.test_gov_evaluation tests.test_gov_documents tests.test_gov_dashboard
	$(PY) -m coverage report --fail-under=100

gov-evaluate:  ## governed versus ungoverned agent; writes results/governance.json and results/GOVERNANCE_REPORT.md (~90 s; ARGS=--quick)
	$(PY) -m governance.evaluation $(ARGS)

gov-docs:  ## generate the risk register and the model and data documentation forms into docs/governance/ (needs results/)
	$(PY) -m governance.documents

gov-dashboard:  ## run the demo day and build results/dashboard.html (open it in a browser) and results/demo_audit_log.jsonl
	$(PY) -m governance.dashboard

report:  ## dashboard screenshots, figures and tables from results/, then the IEEE report PDF in report/ (needs Chrome, Pillow and LaTeX with IEEEtran)
	$(PY) -m governance.screenshots
	$(PY) report/make_assets.py
	cd report && latexmk -pdf -interaction=nonstopmode IEEE_ISO8583_Governance_Report.tex
