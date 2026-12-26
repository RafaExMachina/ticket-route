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


@pytest.mark.parametrize("question,page,term", [
    ("Qual o endereço do painel local?", 1, "192.168.10.1"),
    ("Quantos caracteres deve ter a nova senha?", 1, "12 caracteres"),
    ("Quanto tempo devo aguardar antes de reconectar o cabo?", 2, "30 segundos"),
    ("O que acontece ao pressionar Reset?", 2, "fábrica"),
    ("Como habilitar o isolamento de clientes?", 3, "Aplicar"),
    ("Como encerrar o acesso dos convidados?", 3, "desative"),
])
def test_evidence(manual, question, page, term):
    """Confere o conteúdo da evidência, além do número de página.

    Args:
        manual: Índice local.
        question: Consulta de regressão.
        page: Página esperada.
        term: Passagem necessária.
    """
    doc = manual.search(question)[0]
    assert doc.metadata["page"] == page and term in doc.page_content


@pytest.mark.parametrize("question", ["Qual o preço do roteador?", "Qual a voltagem do roteador?"])
def test_unrelated(manual, question):
    """Evita usar apenas termos genéricos como evidência.

    Args:
        manual: Índice local.
        question: Pergunta sem cobertura.
    """
    assert not manual.search(question)
