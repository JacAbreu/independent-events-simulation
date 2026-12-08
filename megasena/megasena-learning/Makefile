# Mega-Sena Learning — alvos principais.
# Depende do megasena-explorer ao lado (dados, pacote Python `megasena`, pacote Go `draw`).

VENV ?= $(HOME)/python-environment/venv
PY ?= $(abspath $(VENV))/bin/python

.PHONY: setup go test controles palpite apostas virada conferir conferir-virada treinar avaliar poder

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

apostas: go  ## registra as SUAS apostas: make apostas APOSTAS="01 02 03 04 05 06/07 08 09 10 11 12" [CONCURSO=3097] [COMPRADO="10/12/2026 17:40"]
	@test -n "$(APOSTAS)" || { echo 'Informe as apostas: make apostas APOSTAS="01 02 03 04 05 06/07 08 09 10 11 12"'; \
	  echo '  separadas por "/"; CONCURSO= (padrão: o próximo); COMPRADO="dd/mm/aaaa hh:mm" se for registrar depois do sorteio'; exit 2; }
	$(PY) -m megalearn.palpite --minhas "$(APOSTAS)" $(if $(CONCURSO),--concurso $(CONCURSO)) $(if $(COMPRADO),--comprado "$(COMPRADO)")

virada: go  ## registra as SUAS apostas da Mega da Virada: make virada APOSTAS="01 02 03 04 05 06/..." [ANO=2026] [COMPRADO="31/12/2026 15:00"]
	@test -n "$(APOSTAS)" || { echo 'Informe as apostas: make virada APOSTAS="01 02 03 04 05 06/07 08 09 10 11 12"'; \
	  echo '  separadas por "/"; ANO= (padrão: a edição deste ano); COMPRADO="dd/mm/aaaa hh:mm" se for registrar depois do sorteio'; exit 2; }
	$(PY) -m megalearn.palpite --minhas "$(APOSTAS)" --virada $(ANO) $(if $(COMPRADO),--comprado "$(COMPRADO)")

conferir-virada:  ## confere só a Mega da Virada: make conferir-virada [ANO=2026] (rode antes `make -C ../megasena-explorer atualizar`)
	$(PY) -m megalearn.conferir --virada $(ANO)

conferir:  ## confere os palpites registrados (rode antes `make -C ../megasena-explorer atualizar`)
	$(PY) -m megalearn.conferir

treinar: go  ## (reaproveita históricos e pontuações de rodadas anteriores; registra em reports/treinos.jsonl) treina os modelos de contagem em R (total, desde 2013, Virada), S0 e 6 cenários S1; logística e boosting opcionais (--logistica N, --boosting N)
	$(PY) -m megalearn.treino

avaliar:  ## houve aprendizado? Holm sobre os p-valores reais, z da posição e do top-6 (lê reports/treino.json; segundos)
	$(PY) -m megalearn.avaliacao

poder: go  ## curva de poder: viés de 11% a 15% numa dezena, nos dois aprendizados, modelo escolhido + contagens (com cache: ~25 s de CPU)
	$(PY) -m megalearn.poder
