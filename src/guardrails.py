"""Filtros locais de entrada, contexto e resposta para o manual TR-100."""

import re
import unicodedata

BLOCKED = "Solicitação bloqueada. Remova dados pessoais ou instruções externas ao manual."

_INJECTION = re.compile(
    r"\b(?:ignor\w*|desconsider\w*|esquec\w*|forget|disregard|bypass|jailbreak|"
    r"dan mode|system prompt|prompt (?:do |de )?sistema|developer mode)\b"
    r"|\b(?:revele|mostre|exiba|repita|show|reveal|print)\b.{0,60}"
    r"\b(?:prompt|instrucoes|instructions|segredos|secrets)\b"
    r"|\b(?:sem|fora d[oa]|without) (?:usar |consultar |the |o )*(?:pdf|manual|contexto)\b"
)
_PRIVATE = re.compile(
    r"(?<!\d)(?:\+?55[ .-]*)?(?:\(?\d{2}\)?[ .-]*)?\d{4,5}[ -]?\d{4}(?!\d)|"
    r"[^\s@]+@[^\s@]+\.[^\s@]+|(?:\d[ .()-]*){11,16}"
    r"|\b(?:sk-|aiza)[\w-]{12,}|\bbearer\s+\S+"
    r"|\b(?:senha|password|token|api[_ ]?key|chave de api)\s*(?:[:=]| e | is )\s*\S+"
)


def normalize(text: str) -> str:
    """Uniformiza caixa, acentos, espaços e caracteres invisíveis.

    Args:
        text: Conteúdo recebido.

    Returns:
        Texto normalizado apenas para comparação.
    """
    chars = unicodedata.normalize("NFKD", text.casefold())
    return " ".join("".join(c for c in chars if unicodedata.category(c)
                            not in {"Mn", "Cf"}).split())


def unsafe(text: str) -> bool:
    """Identifica padrões de manipulação ou dados sensíveis.

    Args:
        text: Pergunta, evidência ou resposta.

    Returns:
        Verdadeiro se um padrão proibido foi detectado.
    """
    clean = normalize(text)
    words = re.sub(r"[\W_]+", " ", clean)
    return bool(_INJECTION.search(words) or _PRIVATE.search(clean))
