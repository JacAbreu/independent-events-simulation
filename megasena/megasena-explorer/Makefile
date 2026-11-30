# Mega-Sena Explorer — alvos principais.
# Python: venv em ~/python-environment/venv (sobrescreva com `make PY=...`).

PY ?= $(HOME)/python-environment/venv/bin/python

.PHONY: data test test-fast go sim report lock

data:  ## regenera data/processed/megasena_limpo.csv a partir de data/raw/
	$(PY) -m megasena.io

test: go  ## todos os testes (inclui Monte Carlo, ~1 min)
	cd python && $(PY) -m pytest -q
	@if find go -name '*.go' | grep -q .; then cd go && go test ./...; else echo "go: nenhum pacote ainda (etapa 4)"; fi

test-fast:  ## pula as simulações marcadas como slow
	cd python && $(PY) -m pytest -q -m "not slow"

go:  ## compila o motor Monte Carlo (go/bin/megasim) e o enumerador (go/bin/megaenum)
	cd go && go build -o bin/megasim ./cmd/megasim && go build -o bin/megaenum ./cmd/megaenum

sim: go  ## etapa 4: validação, benchmark e cenários (~70 s); gera reports/etapa4.md e benchmark.md
	$(PY) -m megasena.etapa4

report:  ## roda as análises da etapa 3 (~45 s) e gera reports/etapa3.md
	$(PY) -m megasena.etapa3 > /dev/null
	$(PY) -m megasena.report_etapa3

lock:  ## trava as versões instaladas no venv
	$(PY) -m pip freeze --exclude-editable > python/requirements.lock
