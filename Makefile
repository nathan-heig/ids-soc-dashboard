# Demo during the presentation: the IDS API, the SOC console and the network simulator.
#   make demo                    starts the three, opens the console and the simulator (which plays)
#   make demo API_URL=https://…  same with the IDS API on Cloud Run (no local API)
#   make demo MODE=deployed      the deployed model only (default on_alert: retrained after each drift
#                                alert; retrained: every night; compare: deployed + retrained every night)
#   make demo SHADOW=semi_autoencoder   model retrained by the console (default random_forest;
#                                autoencoder or semi_autoencoder need torch and captum)
#   make ready                   backup: every day sent first, opens the console on the final charts
#   make stop                    stops what make started
# The ML repository is expected next to this one (ML=../mlops-project-2026).

ML        ?= ../mlops-project-2026
API_URL   ?= http://localhost:3000
SPEED     ?= normal
MODE      ?= on_alert
SHADOW    ?= random_forest
FRACTION  ?= 0.01
CONSOLE   ?= http://localhost:8501
SIM       ?= http://localhost:8502

VENV      := $(wildcard .venv/bin/)
SOC       := $(VENV)soc
SIMULATOR := $(VENV)simulator
BENTOML   := $(or $(wildcard $(ML)/.venv/bin/bentoml),bentoml)
MODEL     := $(ML)/models/champion/network_intrusion_classifier.bentomodel
LOCAL_API := $(findstring localhost,$(API_URL))
OPEN      := xdg-open

export IDS_API_URL = $(API_URL)
export SOC_URL = $(CONSOLE)

# Start a server in the background (log and pid in data/), then wait for its URL
define start
	@mkdir -p data; if curl -sf $(2) >/dev/null; then echo "$(1) already up"; else \
	  ($(3)) > data/$(1).log 2>&1 & echo $$! > data/$(1).pid; \
	  for i in $$(seq 90); do curl -sf $(2) >/dev/null && break; sleep 1; done; \
	  curl -sf $(2) >/dev/null && echo "$(1) up" || { echo "$(1) did not start, see data/$(1).log"; exit 1; }; fi
endef

.PHONY: help install demo ready api console simulator stop test

help:
	@sed -n '2,11p' Makefile

install:
	python3 -m venv .venv && .venv/bin/pip install -q -e ".[dev]"

data/traffic.parquet:
	$(SIMULATOR) traffic --source $(ML)/data/raw/NF-CICIDS2018-v3.parquet --fraction $(FRACTION)

# IDS API from the ML repository (champion model, BentoML)
api:
ifneq ($(LOCAL_API),)
	@test -f $(MODEL) || { echo "No champion model: run 'dvc pull package' in $(ML)"; exit 1; }
	@$(BENTOML) models import $(MODEL) >/dev/null 2>&1 || true
	$(call start,api,$(API_URL)/readyz,cd $(ML)/src && exec $(abspath $(BENTOML)) serve serve:NetworkIntrusionService --port 3000)
else
	@curl -sf $(API_URL)/readyz >/dev/null && echo "API up at $(API_URL)" || { echo "API not reachable at $(API_URL)"; exit 1; }
endif

console:
	$(call start,console,$(CONSOLE)/api/health,SOC_MODE=$(MODE) SOC_SHADOW_MODEL=$(SHADOW) SOC_ML_DIR=$(abspath $(ML)) SOC_SHADOW_BASE=$(abspath $(ML))/data/prepared exec $(SOC) serve --port 8501)

simulator: data/traffic.parquet
	$(call start,simulator,$(SIM)/api/state,exec $(SIMULATOR) serve --port 8502)

# Live demo: two windows, the simulator plays the days, the console shows what the SOC sees
demo: data/traffic.parquet api
	$(SOC) reset
	@$(MAKE) --no-print-directory console simulator
	@$(OPEN) "$(CONSOLE)" >/dev/null 2>&1 &
	@sleep 1; $(OPEN) "$(SIM)/?play=1&speed=$(SPEED)" >/dev/null 2>&1 &
	@echo "Console: $(CONSOLE)   Simulator: $(SIM)   (make stop to end)"

# Backup: every day sent first, then the console opens on the final charts
ready: data/traffic.parquet api console
	$(SIMULATOR) run --reset
	@$(OPEN) "$(CONSOLE)" >/dev/null 2>&1 &

stop:
	@for s in simulator console api; do \
	  if [ -f data/$$s.pid ]; then kill $$(cat data/$$s.pid) 2>/dev/null; rm -f data/$$s.pid; echo "$$s stopped"; fi; done

test:
	$(VENV)ruff check src tests
	$(VENV)python -m pytest -q
