PYTHON = .venv/bin/python
KAGGLE ?= $(shell command -v kaggle || printf '%s' "$(HOME)/.local/bin/kaggle")
export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 2
export MPLCONFIGDIR = $(CURDIR)/artifacts/matplotlib
export IPYTHONDIR = $(CURDIR)/artifacts/ipython
export JUPYTER_RUNTIME_DIR = $(CURDIR)/artifacts/jupyter
export JUPYTER_CONFIG_DIR = $(CURDIR)/artifacts/jupyter_config

.PHONY: setup data test validate experiment study predict notebook check check-study
setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

data:
	umask 077 && mkdir -p data/raw artifacts
	umask 077 && "$(KAGGLE)" competitions download -c novartis-breastcancer -p data
	umask 077 && python3 -m zipfile -e data/novartis-breastcancer.zip data/raw

test:
	$(PYTHON) -m unittest -v

validate:
	$(PYTHON) validate.py

experiment:
	$(PYTHON) experiment.py
	$(PYTHON) compare.py

study:
	$(PYTHON) study_experiment.py
	$(PYTHON) study_report.py

predict:
	$(PYTHON) predict.py

notebook:
	$(PYTHON) build_notebook.py

check: test predict
	$(PYTHON) build_notebook.py --check

check-study:
	$(PYTHON) predict.py --study
	$(PYTHON) build_notebook.py --study --check

.PHONY: pfn-setup pfn check-pfn
pfn-setup:
	$(PYTHON) -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu
	$(PYTHON) -m pip install -r requirements-pfn.txt
	umask 077 && mkdir -p data/survivalpfn
	umask 077 && "$(KAGGLE)" datasets download leoprovorov/survivalpfn-v01-offline/1 -p data/survivalpfn --unzip

pfn:
	$(PYTHON) pfn_experiment.py
	$(PYTHON) pfn_report.py

check-pfn:
	$(PYTHON) predict.py --pfn
	$(PYTHON) build_notebook.py --pfn --check

.PHONY: peak-source peak peak-pfn peak-core
artifacts/research/peak/novartis-bc-v13-peak-072.py:
	umask 077 && mkdir -p artifacts/research/peak
	umask 077 && "$(KAGGLE)" kernels pull caoyupeng/novartis-bc-v13-peak-072/1 -p artifacts/research/peak -m

peak-source: artifacts/research/peak/novartis-bc-v13-peak-072.py
	$(PYTHON) peak_reference.py

peak: peak-source
	$(PYTHON) peak_experiment.py
	$(PYTHON) peak_report.py

peak-pfn: peak-source
	$(PYTHON) peak_pfn.py
	$(PYTHON) peak_report.py --pfn

peak-core: peak-source
	$(PYTHON) peak_core.py

# Reuse held-out wide and Day 100 predictions from make peak.
TRIO_SEEDS ?= 5
.PHONY: trio trio-report
trio: peak-source
	@test -s artifacts/peak_oof.csv || { echo 'Run make experiment and make peak first.'; exit 1; }
	OMP_NUM_THREADS=1 $(PYTHON) trio_experiment.py --seeds $(TRIO_SEEDS)
	$(PYTHON) trio_report.py --seeds $(TRIO_SEEDS)

trio-report:
	$(PYTHON) trio_report.py --seeds $(TRIO_SEEDS)

.PHONY: check-trio
check-trio: peak-source
	$(PYTHON) trio_candidate.py
	$(PYTHON) build_notebook.py --trio --check

.PHONY: trial trial-report check-trial
trial: peak-source
	$(PYTHON) trial_inputs.py
	OMP_NUM_THREADS=1 $(PYTHON) trial_shift.py
	$(PYTHON) trial_report.py

trial-report:
	$(PYTHON) trial_report.py

TRIAL_RECIPE ?= $(shell $(PYTHON) -c "import csv; print(next(csv.DictReader(open('artifacts/trial_summary.csv')))['recipe'])")
check-trial: peak-source
	$(PYTHON) trial_candidate.py $(TRIAL_RECIPE)
	$(PYTHON) build_notebook.py --trial $(TRIAL_RECIPE) --check

.PHONY: probit probit-report
probit: peak-source
	$(PYTHON) probit_experiment.py
	$(PYTHON) probit_report.py

probit-report:
	$(PYTHON) probit_report.py

.PHONY: check-probit
check-probit: peak-source
	$(PYTHON) probit_candidate.py
	$(PYTHON) build_notebook.py --probit --check
	$(PYTHON) build_notebook.py --probit-only --check

.PHONY: transfer transfer-v13 check-transfer
transfer: peak-source
	$(PYTHON) transfer_checks.py
	$(PYTHON) transfer_experiment.py

transfer-v13: peak-source
	$(PYTHON) transfer_v13.py

TRANSFER_RECIPE ?= $(shell $(PYTHON) -c "import csv; print(next(r['recipe'] for r in csv.DictReader(open('artifacts/transfer_summary.csv')) if r['selected']=='True'))")
check-transfer: peak-source
	$(PYTHON) transfer_candidate.py $(TRANSFER_RECIPE)
	$(PYTHON) build_notebook.py --transfer $(TRANSFER_RECIPE) --check

.PHONY: oblique oblique-report
oblique: peak-source
	OMP_NUM_THREADS=1 $(PYTHON) oblique_experiment.py
	OMP_NUM_THREADS=1 $(PYTHON) oblique_holdout.py
	$(PYTHON) oblique_report.py

oblique-report:
	$(PYTHON) oblique_report.py

.PHONY: domain domain-report check-domain
domain: peak-source
	OMP_NUM_THREADS=1 $(PYTHON) domain_controls.py
	$(PYTHON) domain_experiment.py
	$(PYTHON) domain_report.py

domain-report:
	$(PYTHON) domain_report.py

DOMAIN_VARIANT ?= $(shell $(PYTHON) -c "import csv; print(next(r[0] for r in csv.reader(open('artifacts/domain_summary.csv')) if r[-1]=='True'))")
check-domain: peak-source
	$(PYTHON) domain_candidate.py $(DOMAIN_VARIANT)
	$(PYTHON) build_notebook.py --domain $(DOMAIN_VARIANT) --check

.PHONY: mixture mixture-report check-mixture
mixture: peak-source
	OMP_NUM_THREADS=1 $(PYTHON) mixture_experiment.py
	$(PYTHON) mixture_report.py

mixture-report:
	$(PYTHON) mixture_report.py

check-mixture: peak-source
	$(PYTHON) mixture_candidate.py
	$(PYTHON) build_notebook.py --domain mixture --check

.PHONY: probit-tuning probit-tuning-report check-probit-tuned
probit-tuning: peak-source
	OMP_NUM_THREADS=1 $(PYTHON) probit_tuning_experiment.py --grid
	OMP_NUM_THREADS=1 $(PYTHON) probit_tuning_experiment.py
	OMP_NUM_THREADS=1 $(PYTHON) probit_aft_experiment.py
	$(PYTHON) probit_tuning_report.py

probit-tuning-report:
	$(PYTHON) probit_tuning_report.py

PROBIT_VARIANT ?= aft12_weighted
check-probit-tuned: peak-source
	$(PYTHON) probit_tuning.py $(PROBIT_VARIANT)
	$(PYTHON) build_notebook.py --probit-tuned $(PROBIT_VARIANT) --check

.PHONY: probit-features probit-feature-report check-probit-features
probit-features: peak-source
	OMP_NUM_THREADS=1 $(PYTHON) probit_feature_experiment.py
	OMP_NUM_THREADS=1 $(PYTHON) probit_feature_experiment.py --holdouts
	$(PYTHON) probit_feature_report.py

probit-feature-report:
	$(PYTHON) probit_feature_report.py

PROBIT_FEATURES ?= $(shell $(PYTHON) -c "import csv; print(next(csv.DictReader(open('artifacts/probit_feature_paired.csv')))['candidate'])")
check-probit-features: peak-source
	$(PYTHON) probit_features.py $(PROBIT_FEATURES)
	$(PYTHON) build_notebook.py --probit-features $(PROBIT_FEATURES) --check

.PHONY: probit-ablation probit-ablation-report check-probit-subset
probit-ablation: peak-source
	OMP_NUM_THREADS=1 $(PYTHON) probit_ablation.py
	OMP_NUM_THREADS=1 $(PYTHON) probit_subset.py
	OMP_NUM_THREADS=1 $(PYTHON) probit_subset.py --holdouts
	$(PYTHON) probit_ablation_report.py

probit-ablation-report:
	$(PYTHON) probit_ablation_report.py

check-probit-subset: peak-source
	$(PYTHON) probit_features.py subset
	$(PYTHON) build_notebook.py --probit-features subset --check

.PHONY: test-v14 v14 v14-quick v14-references
test-v14:
	$(PYTHON) -m unittest -v test_v14

v14 v14-quick v14-references: test-v14 peak-source
	umask 077 && OMP_NUM_THREADS=1 $(PYTHON) v14_experiment.py $(if $(filter v14-quick,$@),--quick) $(if $(filter v14-references,$@),--references)

.PHONY: test-v15 v15 v15-quick v15-domains
test-v15:
	$(PYTHON) -m unittest -v test_v14 test_v15

v15 v15-quick v15-domains: test-v15 peak-source
	umask 077 && OMP_NUM_THREADS=1 $(PYTHON) v15_experiment.py $(if $(filter v15,$@),full,$(subst v15-,,$@))

.PHONY: test-v16 v16 v16-quick v16-domains
test-v16:
	$(PYTHON) -m unittest -v test_v14 test_v15 test_v16

v16 v16-quick v16-domains: test-v16 peak-source
	umask 077 && OMP_NUM_THREADS=1 $(PYTHON) v16_experiment.py $(if $(filter v16,$@),full,$(subst v16-,,$@))

.PHONY: test-v17 v17-compare v17
test-v17:
	$(PYTHON) -m unittest -v test_v17

v17-compare: test-v17
	umask 077 && $(PYTHON) v17_compare.py

v17: v17-compare peak-source
	umask 077 && OMP_NUM_THREADS=1 $(PYTHON) v17_notebook.py

.PHONY: audit-v17
audit-v17:
	$(PYTHON) -m unittest -v test_audit_v17
	umask 077 && $(PYTHON) audit_v17.py

.PHONY: test-v18 v18a v18b v18
test-v18:
	$(PYTHON) -m unittest -v test_v18

v18a v18b: test-v18 peak-source
	umask 077 && OMP_NUM_THREADS=1 $(PYTHON) build_v18.py $(subst v18,,$@)

v18: v18b v18a

.PHONY: v18c
v18c: test-v18
	umask 077 && $(PYTHON) v18c.py

.PHONY: test-v19 v19c v19-smoke v19-quick v19b v19a v19
test-v19:
	$(PYTHON) -m unittest -v test_v19

v19c: test-v19
	umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PYTHON) v19.py time

v19-smoke v19-quick v19b: test-v19 peak-source
	umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PYTHON) v19.py $(if $(filter v19b,$@),full,$(subst v19-,,$@))

v19a: test-v19 peak-source
	umask 077 && $(PYTHON) build_v19.py

v19: v19c v19b
	umask 077 && $(PYTHON) build_v19.py
