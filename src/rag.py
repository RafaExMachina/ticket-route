"""Consulta ao manual com páginas de origem."""

import json
import sys

from src.llm import generate
from src.retrieval import ManualIndex

NO_ANSWER = "Não encontrei essa informação no manual."


def answer(index: ManualIndex, question: str) -> dict:
    """Gera uma resposta e identifica as páginas consultadas.

    Args:
        index: Índice local do manual.
        question: Pergunta em português.

    Returns:
        Resposta e páginas recuperadas, sem caminhos locais.
    """
    docs = index.search(question)
    if docs:
        context = [{"pagina": d.metadata["page"], "texto": d.page_content} for d in docs]
        reply = generate(json.dumps({"pergunta": question, "trechos": context},
                                    ensure_ascii=False))
        if reply.rstrip(".") != "SEM_EVIDENCIA":
            return {"resposta": reply, "paginas": sorted({d["pagina"] for d in context})}
    return {"resposta": NO_ANSWER, "paginas": []}


if __name__ == "__main__":
    print(json.dumps(answer(ManualIndex(), " ".join(sys.argv[1:])), ensure_ascii=False))
