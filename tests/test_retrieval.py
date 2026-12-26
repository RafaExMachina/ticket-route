"""Testes locais de recuperação no PDF."""

import pytest

from src.retrieval import ManualIndex


@pytest.fixture(scope="module")
def manual():
    """Carrega o PDF uma vez.

    Returns:
        Índice FAISS do manual.
    """
    return ManualIndex()


@pytest.mark.parametrize("question,page,term", [
    ("Como alterar a senha do Wi-Fi?", 1, "Salvar"),
    ("Como reiniciar o roteador?", 2, "30 segundos"),
    ("Como configurar a rede de visitantes?", 3, "Isolamento"),
])
def test_source(manual, question, page, term):
    """Confere a primeira evidência de cada tema.

    Args:
        manual: Índice local.
        question: Consulta de teste.
        page: Página esperada.
        term: Evidência esperada.
    """
    first = manual.search(question)[0]
    assert first.metadata == {"source": "manual.pdf", "page": page}
    assert term in first.page_content


def test_unknown(manual):
    """Evita resultados arbitrários.

    Args:
        manual: Índice local.
    """
    assert manual.search("astronomia planetas galáxias") == []


def test_chunks(manual):
    """Verifica a divisão em trechos.

    Args:
        manual: Índice local.
    """
    assert len(manual.chunks) > 3
    assert all(0 < len(doc.page_content) <= 410 for doc in manual.chunks)
