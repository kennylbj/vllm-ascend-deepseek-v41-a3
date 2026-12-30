SHELL := /bin/bash
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
S := $(ROOT)/scripts

.PHONY: help start stop restart status logs
help:
	@echo "make start | stop | restart | status | logs"
	@echo "Setup: make checkpoint    Verify: make smoke | acceptance | test | image-test"

start restart status logs:
	@bash "$(S)/watchdog.sh" $@

stop:
	@bash "$(S)/watchdog.sh" stop --all

# Compatibility and maintenance targets. Keep the original stop-monitor semantics.
.PHONY: watchdog-start watchdog-stop watchdog-status drain-stop resume serve kill router-restart
watchdog-start watchdog-stop watchdog-status:
	@bash "$(S)/watchdog.sh" $(@:watchdog-%=%)

drain-stop resume:
	@bash "$(S)/watchdog.sh" $@

serve:
	bash "$(S)/serve.sh"

kill: stop

router-restart:
	ROUTER_RESTART=1 bash "$(S)/serve.sh"

.PHONY: container-up container-down container-status container-shell container-recreate container-cmd
container-up container-down container-status container-shell container-recreate:
	bash "$(S)/container.sh" $(@:container-%=%)

container-cmd:
	bash "$(S)/container.sh" print-cmd

.PHONY: doctor setup patches verify probe
doctor:
	bash "$(S)/doctor.sh"

setup:
	bash "$(S)/setup_rootfs.sh"

patches:
	bash "$(S)/apply_patches.sh" apply

verify:
	bash "$(S)/apply_patches.sh" verify

probe:
	DSV41_PROBE=1 bash "$(S)/serve.sh"

.PHONY: checkpoint hccl smoke runtime-check acceptance serving-test bench bench8 bench4 analyze
checkpoint hccl smoke runtime-check acceptance serving-test bench bench8 bench4:
	bash "$(S)/run_check.sh" $@

analyze:
	@test -n "$(LOG)" || { echo "usage: make analyze LOG=logs/serve_xxx.log"; exit 2; }
	python3 "$(S)/tools/analyze_serve_log.py" "$(LOG)" $(ARGS)

.PHONY: lint test image-test clean
test:
	python3 -m unittest discover -s "$(ROOT)/tests" -v

image-test:
	bash "$(ROOT)/tests/ut/run_image.sh"

lint:
	@for f in scripts/*.sh examples/*.sh tests/ut/*.sh; do bash -n "$$f" || exit 1; done
	@python3 -m compileall -q scripts tests examples
	@python3 -c "import ast,pathlib; [ast.parse(p.read_text(), str(p), feature_version=(3,7)) for d in ('scripts','tests','examples') for p in pathlib.Path(d).rglob('*.py') if 'ut' not in p.parts]; print('py3.7 syntax ok')"
	@if command -v shellcheck >/dev/null 2>&1; then shellcheck -S error scripts/*.sh examples/*.sh; fi

clean:
	find scripts tests examples -type d -name __pycache__ -prune -exec rm -rf {} +
