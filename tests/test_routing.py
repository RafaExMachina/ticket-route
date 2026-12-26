"""Testes da política de encaminhamento."""

import numpy as np

from src.train import tune


def test_no_support():
    """Impede seleção de limiar com poucos exemplos."""
    assert tune(["tecnico"] * 29, np.ones(29), np.ones(29, bool)) > 1


def test_threshold():
    """Rejeita o grupo empatado que derrubaria a precisão."""
    labels = ["tecnico"] * 30 + ["geral"] * 10
    margins = np.array([.8] * 30 + [.2] * 10)
    assert tune(labels, margins, np.ones(40, bool)) == .8


def test_macro_with_abstention():
    """Mantém as classes reais como denominador mesmo com abstenções."""
    from src.train import evaluate

    labels = np.array(["tecnico", "geral"])
    scores = evaluate(labels, np.array(["tecnico", "indeterminado"]), np.array([True, False]))
    assert scores["f1_macro"] == .5
