"""Treina e registra os classificadores de suporte."""

import json
import os
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.utils.class_weight import compute_sample_weight

from src.data import GROUPS, SHA, URL, load
from src.routing import classify


def tune(labels, margin, eligible):
    """Escolhe a maior cobertura com precisão técnica de pelo menos 88%.

    Args:
        labels: Classes reais de validação.
        margin: Margens do classificador.
        eligible: Candidatos técnicos com vocabulário conhecido.

    Returns:
        Limiar validado com pelo menos 30 envios ou bloqueio total.
    """
    order = np.argsort(-margin[eligible])
    scores = margin[eligible][order]
    hits = np.cumsum(np.asarray(labels)[eligible][order] == "tecnico")
    for n in range(len(scores), 29, -1):
        if n < len(scores) and scores[n] == scores[n-1]:
            continue
        if hits[n-1] >= .88 * n:
            return float(scores[n-1])
    return 1e9


def evaluate(y, pred, send):
    """Mede classificação e roteamento separadamente.

    Args:
        y: Rótulos reais.
        pred: Rótulos previstos.
        send: Máscara de envio automático.

    Returns:
        Métricas numéricas para o MLflow.
    """
    tech = np.asarray(y) == "tecnico"
    hits = int((tech & send).sum())
    return dict(accuracy=accuracy_score(y, pred), f1_macro=f1_score(y, pred, labels=np.unique(y), average="macro"),
                rag_fp=int((send & ~tech).sum()), rag_tp=hits,
                rag_precision=hits / max(1, int(send.sum())),
                rag_recall=hits / max(1, int(tech.sum())))


def fit_model(model, frame):
    """Ajusta o pipeline com pesos calculados apenas na partição de ajuste.

    Args:
        model: Pipeline de vetorização e classificação.
        frame: Exemplos de treino.
    """
    step = model.steps[-1][0]
    params = {} if isinstance(model[-1], LinearSVC) else {
        step + "__sample_weight": compute_sample_weight("balanced", frame.y)}
    model.fit(frame.x, frame.y, **params)


def train():
    """Compara três candidatos e publica o vencedor por F1 macro e cobertura técnica."""
    df = load()
    dev, test = train_test_split(df, stratify=df.y, test_size=.2, random_state=42)
    fit, val = train_test_split(dev, stratify=dev.y, test_size=.2, random_state=42)
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(uri)
    name = "TicketRoute-CV-v2"
    if uri.startswith("sqlite:"):
        name += "-SQLite"
    if uri.startswith("sqlite:") and not mlflow.get_experiment_by_name(name):
        mlflow.create_experiment(name, artifact_location=Path("artifacts/etapa1").resolve().as_uri())
    mlflow.set_experiment(name)
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    candidates = []
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for estimator in [LinearSVC(class_weight="balanced", random_state=42, dual=True),
                      LogisticRegression(C=4, max_iter=500, random_state=42),
                      MultinomialNB(alpha=.1, fit_prior=False)]:
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                              max_features=60000, sublinear_tf=True), estimator)
        predictions = {False: [], True: []}
        for train_ids, check_ids in folds.split(fit.x, fit.y):
            fit_model(model, fit.iloc[train_ids])
            check = fit.iloc[check_ids]
            for bonus, rows in predictions.items():
                model.use_bonus = bonus
                pred, margin, eligible = classify(model, check.x, 0)
                rows.append(pd.DataFrame(dict(y=check.y, pred=pred, margin=margin,
                                              eligible=eligible)))
        for bonus, rows in predictions.items():
            cv = pd.concat(rows)
            gate = tune(cv.y, cv.margin.to_numpy(), cv.eligible.to_numpy())
            raw = evaluate(cv.y, cv.pred, cv.eligible)
            metrics = evaluate(cv.y, cv.pred, cv.eligible & (cv.margin >= gate))
            label = type(estimator).__name__ + ("-bonus" if bonus else "-base")
            with mlflow.start_run(run_name=label) as run:
                mlflow.log_params(dict(seed=42, treino=len(fit), calibracao=len(val),
                                       teste=len(test), sha256=SHA, idioma="en", folds=3,
                                       modelo=str(estimator), bonus=bonus, cv_threshold=gate,
                                       tfidf=str(model[0])))
                mlflow.log_metrics({"cv_" + k: v for k, v in metrics.items()})
                mlflow.log_metrics({"raw_" + k: v for k, v in raw.items()})
                rank = metrics["f1_macro"] + .1 * metrics["rag_recall"]
                candidates.append((rank, model, bonus, run.info.run_id))
                print(label, metrics, flush=True)

    _, model, model_bonus, run_id = max(candidates, key=lambda item: item[0])
    model.use_bonus = model_bonus
    fit_model(model, fit)
    _, margin, eligible = classify(model, val.x, 0)
    threshold = tune(val.y, margin, eligible)
    pred, _, send = classify(model, test.x, threshold)
    scores = evaluate(test.y, pred, send)
    report = dict(metrics=scores, train=len(fit), bonus=model_bonus, validation=len(val), test=len(test),
                  source=URL, groups=GROUPS, threshold=threshold, run_id=run_id,
                  classes=classification_report(test.y, pred, labels=model.classes_, output_dict=True, zero_division=0))
    labels = np.unique(np.append(model.classes_, pred))
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("selecionado", "sim")
        mlflow.log_param("threshold", threshold)
        mlflow.log_param("class_weights", "balanced")
        mlflow.log_param("calibration_size", len(val))
        mlflow.log_metrics(scores)
        (out/"report.json").write_text(json.dumps(report, indent=2))
        pd.DataFrame(confusion_matrix(test.y, pred, labels=labels), index=labels,
                     columns=labels).to_csv(out/"confusion.csv", index_label="real")
        joblib.dump(dict(model=model, run_id=run_id, threshold=threshold),
                    out/"model.joblib", compress=3)
        for filename in ["report.json", "confusion.csv", "model.joblib"]:
            mlflow.log_artifact(str(out/filename))
        for path in Path("src").glob("*.py"):
            mlflow.log_artifact(str(path), artifact_path="codigo")
        print(model[-1], scores)


if __name__ == "__main__":
    train()
