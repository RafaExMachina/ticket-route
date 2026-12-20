"""API de triagem de chamados."""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.data import clean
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
    yield


app = FastAPI(title="Triagem de suporte", version="1.0", lifespan=lifespan)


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
