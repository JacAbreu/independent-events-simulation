import pytest

from megasena import io


@pytest.fixture(scope="session")
def raw():
    """Planilha + concursos da API posteriores a ela (o que o `make data` lê)."""
    return io.load_sources()


@pytest.fixture(scope="session")
def df(raw):
    """Dataset limpo gerado a partir dos dados brutos (não do CSV em disco)."""
    return io.clean(raw)


LAST_SEEN = 3091  # concursos > 3091 reservados ao teste prospectivo de H1


@pytest.fixture(scope="session")
def d(df):
    """Sorteios dos concursos 1–3091: os números publicados são desses concursos,
    e os seguintes não podem entrar em análise antes do teste de H1."""
    return io.draws(df[df["Concurso"] <= LAST_SEEN])


@pytest.fixture(autouse=True)
def _periodo_h1():
    """Os testes rodam no modo padrão (1–3091), mesmo com MEGASENA_PERIODO=tudo no ambiente."""
    from megasena import periodo
    periodo.usar_tudo(False)
    yield
    periodo.usar_tudo(False)
