# Mega-Sena Learning — alvos principais.
# Depende do megasena-explorer ao lado (dados, pacote Python `megasena`, pacote Go `draw`).

VENV ?= $(HOME)/python-environment/venv
PY ?= $(abspath $(VENV))/bin/python

.PHONY: setup go test controles palpite conferir treinar

setup:  ## instala o explorer e este pacote no venv (editáveis) e compila o Go
	$(MAKE) -C ../megasena-explorer setup VENV=$(VENV)
	$(PY) -m pip install -q -e "python/[dev]"
	$(MAKE) go

go:  ## compila go/bin/megalearn (workspace go.work inclui o explorer)
	cd go && go build -o bin/megalearn ./cmd/megalearn

test: go  ## testes Go e Python (inclui Go × Python no walk-forward real)
	cd go && go test ./...
	cd python && $(PY) -m pytest -q

controles: go  ## trilha R × S0 (justo) × S1 (viés plantado) com o modelo de contagem (~4 s)
	$(PY) -m megalearn.controles

DEZENAS ?= 6
palpite: go  ## pede ao modelo um palpite para o próximo concurso e registra: make palpite [DEZENAS=8]
	$(PY) -m megalearn.palpite --dezenas $(DEZENAS)

conferir:  ## confere os palpites registrados (rode antes `make -C ../megasena-explorer atualizar`)
	$(PY) -m megalearn.conferir

treinar: go  ## treina e avalia todos os modelos nas trilhas R, S0, S1 e escolhe o do palpite (~6 min de CPU, ~2 min de relógio)
	$(PY) -m megalearn.treino
