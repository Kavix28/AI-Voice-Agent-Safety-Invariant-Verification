PYTHON ?= python
PYTEST ?= pytest
UVICORN ?= uvicorn

.PHONY: run test benchmark ui prebuild

prebuild:
	$(PYTHON) -m src.engine.tier2_semantic --prebuild

test:
	$(PYTEST) -v

benchmark:
	$(PYTHON) -m src.simulator.load_generator

run: test benchmark

ui:
	$(UVICORN) src.api.server:app --host 0.0.0.0 --port 8000
