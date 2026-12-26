"""API de triagem de chamados."""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.data import clean
from src.llm import ProviderError
from src.rag import answer
from src.retrieval import ManualIndex
from src.routing import classify


class Ticket(BaseModel):
    """Entrada em inglês para triagem."""

    model_config = ConfigDict(extra="forbid")
    texto: str = Field(min_length=1, max_length=1000,
                       examples=["My VPN connection fails after the latest update."])

    @field_validator("texto")
    @classmethod
    def validate_text(cls, value):
        """Valida o conteúdo após limpeza.

        Args:
            value: Texto recebido.

        Returns:
            Texto normalizado.

        Raises:
            ValueError: Se não restarem letras.
        """
        text = clean(value)
        if not any(c.isalpha() for c in text):
            raise ValueError("Informe o chamado em inglês com texto válido.")
        return text


class Result(BaseModel):
    """Decisão de triagem vinculada ao experimento."""

    categoria: str
    encaminhar_rag: bool
    run_id: str


@asynccontextmanager
async def lifespan(app):
    """Carrega o modelo durante a inicialização.

    Args:
        app: Instância FastAPI.

    Yields:
        Controle para a aplicação.
    """
    path = Path("outputs/model.joblib")
    if not path.exists():
        raise RuntimeError("Execute python -m src.train antes de iniciar a API.")
    app.state.bundle = joblib.load(path)
    if "threshold" not in app.state.bundle:
        raise RuntimeError("Modelo antigo. Execute python -m src.train.")
    app.state.manual = ManualIndex()
    yield


app = FastAPI(title="TicketRoute", version="0.2.0", lifespan=lifespan)


@app.get("/health")
def health():
    """Verifica a disponibilidade.

    Returns:
        Estado do serviço e identificador do treino.
    """
    return {"status": "ok", "run_id": app.state.bundle["run_id"]}


@app.post("/predict", response_model=Result)
def predict(ticket: Ticket):
    """Classifica o chamado e avalia a margem para o RAG.

    Args:
        ticket: Chamado validado.

    Returns:
        Categoria, decisão de envio e identificador do treino.
    """
    bundle = app.state.bundle
    labels, _, send = classify(bundle["model"], [ticket.texto], bundle["threshold"])
    return Result(categoria=labels[0], encaminhar_rag=bool(send[0]),
                  run_id=bundle["run_id"])


class ChatRequest(BaseModel):
    """Pergunta sobre o manual em português."""

    model_config = ConfigDict(extra="forbid")
    pergunta: str = Field(min_length=1, max_length=1000, pattern="[A-Za-zÀ-ÖØ-öø-ÿ]",
                          examples=["Como reiniciar o roteador?"])


class ChatResponse(BaseModel):
    """Resposta e páginas recuperadas, numeradas a partir de um."""

    resposta: str
    paginas: list[int]


@app.post("/chat", response_model=ChatResponse, summary="Consultar o manual do TR-100",
          responses={503: {"description": "Provedor de geração indisponível"}})
def chat(body: ChatRequest):
    """Consulta o manual em português. Bloqueios e recusas retornam páginas vazias.

    Args:
        body: Pergunta validada.

    Returns:
        Resposta do pipeline com as páginas de contexto.

    Raises:
        HTTPException: Se o provedor estiver indisponível.
    """
    try:
        return answer(app.state.manual, body.pergunta.strip())
    except ProviderError:
        raise HTTPException(status_code=503, detail="Serviço de geração indisponível.") from None


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    """Evita refletir o conteúdo recebido nos erros HTTP 422.

    Args:
        request: Requisição rejeitada.
        exc: Falha de validação do FastAPI.

    Returns:
        Erros sem valores, nomes arbitrários de campos ou contexto privado.
    """
    errors = [{"loc": ["body"], "msg": "Entrada inválida.", "type": err["type"]}
              for err in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


class SupportRequest(Ticket, ChatRequest):
    """Chamado em inglês e pergunta correspondente em português."""


class SupportResult(Result):
    """Decisão de triagem e eventual consulta ao manual."""

    consulta: ChatResponse | None
    revisao_humana: bool


@app.post("/support", response_model=SupportResult, summary="Triar e consultar o manual",
          responses={503: {"description": "Provedor indisponível"}})
def support(body: SupportRequest):
    """Aciona o manual somente quando a política de triagem autoriza.

    Args:
        body: Chamado e pergunta fornecidos pelo cliente.

    Returns:
        Categoria, autorização, resultado da consulta e necessidade de revisão.
    """
    decision = predict(body)
    result = None
    if decision.encaminhar_rag:
        result = ChatResponse.model_validate(chat(body))
    review = (decision.categoria == "indeterminado" or
              (decision.categoria == "tecnico" and not (result and result.paginas)))
    return SupportResult(**decision.model_dump(), consulta=result, revisao_humana=review)
