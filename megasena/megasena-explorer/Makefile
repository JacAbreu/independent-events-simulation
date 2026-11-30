# Mega-Sena Explorer — alvos principais.
# Python: venv em ~/python-environment/venv (sobrescreva com `make VENV=...`).
# Primeira vez: `make setup`.

VENV ?= $(HOME)/python-environment/venv
PY ?= $(abspath $(VENV))/bin/python

.PHONY: setup data atualizar geral h1 relatorios tudo test test-fast go sim report lock

setup:  ## prepara o ambiente: cria o venv (se faltar), instala o pacote e compila o Go
	@command -v python3 >/dev/null || { echo "instale o Python 3.12+"; exit 1; }
	@command -v go >/dev/null || { echo "instale o Go 1.27+ (https://go.dev/dl)"; exit 1; }
	@test -x $(PY) || python3 -m venv $(abspath $(VENV)) || { echo "no Debian/Ubuntu: sudo apt install python3-venv"; exit 1; }
	$(PY) -m pip install -q --upgrade pip
	# só as dependências do projeto, nas versões travadas do lock (usado como restrição)
	$(PY) -m pip install -q -c python/requirements.lock -e "python/[dev]"
	$(MAKE) go
	@echo
	@echo "Pronto. Ative o ambiente com:  source $(abspath $(VENV))/bin/activate"
	@echo "Teste com:                     python -m megasena.prob 3 14 15 32 47 59"

data:  ## regenera data/processed/megasena_limpo.csv a partir de data/raw/
	$(PY) -m megasena.io

atualizar:  ## baixa os resultados novos da Caixa (planilha oficial ou API) e regera data/processed/
	$(PY) -m megasena.atualizar

DEZENAS ?= 3 14 15 32 47 59
# PERIODO=tudo: as análises vão até o último concurso (padrão: 1–3091, ver megasena.periodo)
ifeq ($(PERIODO),tudo)
export MEGASENA_PERIODO = tudo
endif
geral: go  ## roda todas as análises para uma aposta e mostra a visão geral (~12 s): make geral DEZENAS="..." [PERIODO=tudo]
	$(PY) -m megasena.geral $(DEZENAS)

h1:  ## teste confirmatório de H1 (concursos 3092–3541): situação e, com B completo, o resultado
	$(PY) -m megasena.h1

relatorios: go  ## regera todos os relatórios (etapa3, etapa4, benchmark), sem baixar nada (~2 min)
	$(MAKE) report
	$(MAKE) sim

tudo: go  ## atualiza os dados, regera os relatórios, roda o geral e a situação de H1 (~2,5 min): make tudo DEZENAS="..."
	$(MAKE) atualizar
	$(MAKE) relatorios
	$(MAKE) geral DEZENAS="$(DEZENAS)"
	$(MAKE) h1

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
