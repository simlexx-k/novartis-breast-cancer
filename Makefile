PYTHON = .venv/bin/python
KAGGLE ?= $(shell command -v kaggle || printf '%s' "$(HOME)/.local/bin/kaggle")
export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 2
export MPLCONFIGDIR = $(CURDIR)/artifacts/matplotlib
export IPYTHONDIR = $(CURDIR)/artifacts/ipython
export JUPYTER_RUNTIME_DIR = $(CURDIR)/artifacts/jupyter
export JUPYTER_CONFIG_DIR = $(CURDIR)/artifacts/jupyter_config

.PHONY: setup data test validate predict notebook check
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

predict:
	$(PYTHON) predict.py

notebook:
	$(PYTHON) build_notebook.py

check: test predict
	$(PYTHON) build_notebook.py --check
