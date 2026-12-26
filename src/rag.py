"""Consulta ao manual com páginas de origem."""

import json
import sys

from src.guardrails import BLOCKED, unsafe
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
    if len(question) > 1000 or unsafe(question):
        return {"resposta": BLOCKED, "paginas": []}
    docs = [doc for doc in index.search(question) if not unsafe(doc.page_content)]
    if docs:
        context = [{"id": i, "texto": doc.page_content} for i, doc in enumerate(docs, 1)]
        reply = generate(json.dumps({"pergunta": question, "trechos": context},
                                    ensure_ascii=False))
        try:
            result = json.loads(reply)
        except (ValueError, RecursionError):
            result = None
        if isinstance(result, dict) and set(result) == {"ids"}:
            ids = result["ids"]
            if (isinstance(ids, list) and 0 < len(ids) <= len(docs)
                    and all(type(i) is int and 1 <= i <= len(docs) for i in ids)
                    and len(set(ids)) == len(ids)):
                selected = [doc for i, doc in enumerate(docs, 1) if i in ids]
                return {"resposta": "\n".join(d.page_content for d in selected),
                        "paginas": sorted({d.metadata["page"] for d in selected})}
    return {"resposta": NO_ANSWER, "paginas": []}


if __name__ == "__main__":
    print(json.dumps(answer(ManualIndex(), " ".join(sys.argv[1:])), ensure_ascii=False))
