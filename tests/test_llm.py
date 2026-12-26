"""Contratos HTTP e recuperação sem rede ou credenciais reais."""

from unittest.mock import Mock
import httpx
import pytest

from src import llm, rag
from src.retrieval import ManualIndex


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """Isola a configuração e bloqueia chamadas inesperadas.

    Args:
        monkeypatch: Substituições temporárias do pytest.
    """
    for name in ("GEMINI_API_KEY", "GEMINI_MODEL", "OLLAMA_BASE_URL", "OLLAMA_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(llm, "dotenv_values", lambda path: {})
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: pytest.fail("HTTP inesperado"))


@pytest.mark.parametrize("provider", ["ollama", "gemini"])
def test_answer(monkeypatch, provider):
    """Confere URL, autenticação, evidência e interpretação do retorno.

    Args:
        monkeypatch: Substituições temporárias.
        provider: Provedor simulado.
    """
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("GEMINI_API_KEY", "teste")
    reply = "Aguarde 30 segundos."

    def post(url, **kwargs):
        """Simula o formato HTTP de cada provedor.

        Args:
            url: Endereço escolhido.
            **kwargs: Parâmetros da chamada.

        Returns:
            Resposta HTTP simulada.
        """
        body = kwargs["json"]
        assert "30 segundos" in str(body)
        if provider == "ollama":
            assert url == "http://127.0.0.1:11434/api/chat"
            assert not kwargs["headers"]
            data = {"message": {"content": reply}}
        else:
            assert url.endswith(":generateContent")
            assert kwargs["headers"]["x-goog-api-key"] == "teste"
            data = {"candidates": [{"content": {"parts": [{"text": reply}]}}]}
        return httpx.Response(200, json=data, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    result = rag.answer(ManualIndex(), "Como reiniciar o roteador?")
    assert result["resposta"] == reply
    assert 2 in result["paginas"]


@pytest.mark.parametrize("provider", ["gemini", "invalido"])
def test_configuration(monkeypatch, provider):
    """Recusa provedor desconhecido e Gemini sem chave.

    Args:
        monkeypatch: Substituições temporárias.
        provider: Valor de configuração.
    """
    monkeypatch.setenv("LLM_PROVIDER", provider)
    with pytest.raises(llm.ProviderError):
        llm.generate("teste")


def test_no_context():
    """Evita chamadas externas quando não há evidência."""
    assert rag.answer(ManualIndex(), "astronomia planetas")["paginas"] == []


def test_timeout(monkeypatch):
    """Garante que a indisponibilidade local não acione outro provedor.

    Args:
        monkeypatch: Substituições temporárias.
    """
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: pytest.fail("HTTP inesperado"))
    post = Mock(side_effect=httpx.ReadTimeout("timeout"))
    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(llm.ProviderError):
        llm.generate("teste")
    post.assert_called_once()


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429, 503])
def test_provider_status(monkeypatch, status):
    """Preserva o código HTTP sem revelar dados do provedor.

    Args:
        monkeypatch: Substitui a comunicação HTTP.
        status: Código retornado pela API.
    """
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "teste")
    response = httpx.Response(status, text="privado", request=httpx.Request(
        "POST", "https://example.org"))
    monkeypatch.setattr(httpx, "post", Mock(return_value=response))
    with pytest.raises(llm.ProviderError, match=f"HTTP {status}") as error:
        llm.generate("teste")
    assert "privado" not in str(error.value)
