"""Política de triagem compartilhada pelo treino e pela API."""

import numpy as np


def classify(model, texts, threshold):
    """Calcula classe e autorização para consulta automática.

    Args:
        model: Pipeline multiclasse ajustado.
        texts: Sequência de chamados limpos.
        threshold: Diferença mínima entre os dois maiores escores.

    Returns:
        Categorias, margens e indicadores booleanos de envio.
    """
    features = model[0].transform(texts)
    estimator = model[-1]
    if hasattr(estimator, "decision_function"):
        score = estimator.decision_function(features)
        bonuses = (.18, .30)
    else:
        score = estimator.predict_proba(features)
        bonuses = (.08, .12)
    for label, bonus in zip(("trocas", "vendas"), bonuses if getattr(model, "use_bonus", True) else ()):
        score[:, model.classes_ == label] += bonus
    labels = model.classes_[score.argmax(axis=1)]
    top = np.sort(score, axis=1)
    margin = top[:, -1] - top[:, -2]
    known = features.getnnz(axis=1) > 0
    labels = np.where(known, labels, "indeterminado")
    return labels, margin, (labels == "tecnico") & (margin >= threshold) & known
