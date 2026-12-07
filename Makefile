PYTHON ?= python
export PYTHONPATH := $(CURDIR)/services/api:$(CURDIR)/packages/wemove-codes:$(CURDIR)/packages/python-sdk:$(CURDIR)
.PHONY: dev build test test-codec test-geometry e2e compose-up compose-down migrate seed lint

dev:
	$(PYTHON) scripts/start_local.py
build:
	$(PYTHON) scripts/build_web.py
test:
	node --test tests/node/*.test.cjs
	$(PYTHON) -m pytest -q tests/python
test-codec:
	node --test tests/node/*.test.cjs
	$(PYTHON) -m pytest -q tests/python/test_core.py
test-geometry:
	node --test tests/node/*.test.cjs
e2e:
	$(PYTHON) tests/e2e/platform_browser.py
	$(PYTHON) tests/e2e/assembly_workspace.py
	$(PYTHON) tests/e2e/inventory_workspace.py
compose-up:
	docker compose --env-file .env -f infra/docker-compose.yml up --build -d
compose-down:
	docker compose --env-file .env -f infra/docker-compose.yml down
migrate:
	$(PYTHON) -m alembic -c infra/alembic.ini upgrade head
seed:
	$(PYTHON) -c "from wemove.db import init; from wemove.seed import seed; init(); seed()"
lint:
	$(PYTHON) -m compileall -q services algorithms packages/python-sdk packages/wemove-codes
	$(PYTHON) scripts/build_web.py
