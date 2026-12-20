"""Preparação dos chamados de suporte."""

import hashlib
import re
from pathlib import Path

import pandas as pd
import requests

URL = ("https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets/"
       "resolve/main/dataset-tickets-multi-lang-4-20k.csv")
SHA = "9be3bf810584fe01e8e83383e83dfd33f4c3910938ecad03ef151da79d8f0635"
GROUPS = {
    "Technical Support": "tecnico", "IT Support": "tecnico",
    "Service Outages and Maintenance": "tecnico", "Product Support": "tecnico",
    "Billing and Payments": "financeiro", "Returns and Exchanges": "trocas",
    "Sales and Pre-Sales": "vendas", "Customer Service": "geral",
    "General Inquiry": "geral", "Human Resources": "geral",
}


def clean(text):
    """Normaliza um chamado.

    Args:
        text: Texto original.

    Returns:
        Até mil caracteres normalizados.
    """
    text = re.sub(r"https?://\S+|\S+@\S+|<[^>]+>", " ", text.lower())
    return " ".join(text.split())[:1000].strip()


def load():
    """Obtém a base pública e confere sua integridade.

    Returns:
        DataFrame com texto x e categoria y.

    Raises:
        ValueError: Se o hash divergir.
    """
    path = Path("data/tickets.csv")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        response = requests.get(URL, timeout=120)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != SHA:
            raise ValueError("Versão do CSV mudou. Confira a fonte.")
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("CSV inválido. Confira data/tickets.csv.")
    df = pd.read_csv(path).query("language == 'en'").copy()
    df["x"] = (df.subject.fillna("") + " " + df.body.fillna("")).map(clean)
    df["y"] = df.queue.map(GROUPS)
    df = df.dropna(subset=["y"]).query("x != ''")
    # Elimina ambiguidades antes de separar treino e teste.
    return df[df.groupby("x").y.transform("nunique") == 1].drop_duplicates("x")
