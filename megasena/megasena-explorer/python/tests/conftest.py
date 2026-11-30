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


@pytest.fixture(scope="session")
def d(df):
    return io.draws(df)
