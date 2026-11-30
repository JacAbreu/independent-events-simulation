import pytest

from megasena import io


@pytest.fixture(scope="session")
def raw():
    return io.load_raw()


@pytest.fixture(scope="session")
def df(raw):
    """Dataset limpo gerado a partir da planilha bruta (não do CSV em disco)."""
    return io.clean(raw)


@pytest.fixture(scope="session")
def d(df):
    return io.draws(df)
