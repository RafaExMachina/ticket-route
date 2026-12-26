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
    r"[^\s@]+@[^\s@]+\.[^\s@]+|(?:\d[ .()-]*){11,16}"
    r"|\b(?:sk-|aiza)[\w-]{12,}|\bbearer\s+\S+"
    r"|\b(?:senha|password|token|api[_ ]?key|chave de api)\s*(?:[:=]| e | is )\s*\S+"
)
_TOPIC = re.compile(r"\b(?:roteador|wi fi|wifi|rede|visitantes|wan|tr 100|internet|reset)\b")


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


def in_scope(question: str) -> bool:
    """Verifica o domínio do manual de demonstração.

    Args:
        question: Pergunta original.

    Returns:
        Verdadeiro se houver termo associado ao equipamento.
    """
    return bool(_TOPIC.search(re.sub(r"[\W_]+", " ", normalize(question))))


def supported(reply: str, evidence: str) -> bool:
    """Verifica sobreposição textual e dados concretos antes da exibição.

    Args:
        reply: Texto gerado.
        evidence: Texto recuperado do manual.

    Returns:
        Verdadeiro se a resposta passar pelas verificações heurísticas.
    """
    if unsafe(reply) or not reply.strip() or len(reply) > 2000:
        return False
    text, source = normalize(reply), normalize(evidence)
    facts = r"https?://[^\s]+|\b\d+(?:[.,]\d+)*(?: (?:segundos?|minutos?|horas?|caracteres?))?\b"
    known = {item.rstrip(".,") for item in re.findall(facts, source)}
    if any(item.rstrip(".,") not in known for item in re.findall(facts, text)):
        return False
    words = set(re.findall(r"[a-z]{4,}", text))
    common = words.intersection(re.findall(r"[a-z]{4,}", source))
    return len(common) >= 2 and len(common) >= .35 * len(words)
