"""Replay the paper with python -m src.paper_preprocessing from the project root."""
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src.academic_experiments import build


def main():
    data = pd.read_csv("data/train.csv")
    train, test, y, truth = train_test_split(
        data.drop(columns="Survived"), data.Survived, stratify=data.Survived,
        random_state=42, test_size=0.2
    )
    variants = {
        "Temel": {}, "Ortalama yaş": {"age": "mean"},
        "Sınıf medyanı": {"age": "group"}, "Log ücret": {"transform": "log"},
        "Robust ölçek": {"scale": "robust"}, "Yolcu özellikleri": {"features": True},
        "Birleşik": {"features": True, "age": "group", "transform": "log"}
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    rows = []
    predictions = {}
    for name, options in variants.items():
        model = build(model=LogisticRegression(solver="liblinear", max_iter=2000), **options)
        scores = cross_validate(model, train, y, cv=cv, scoring=["accuracy", "f1"])
        for fold, (accuracy, f1) in enumerate(zip(scores["test_accuracy"], scores["test_f1"]), 1):
            rows.append((name, fold, accuracy, f1))
        if name in ("Temel", "Yolcu özellikleri", "Birleşik"):
            pred = model.fit(train, y).predict(test)
            predictions[name] = pred == truth
            print(name, accuracy_score(truth, pred), f1_score(truth, pred), confusion_matrix(truth, pred))
    results = pd.DataFrame(rows, columns=["variant", "fold", "accuracy", "f1"])
    dest = Path("outputs/academic/paper_preprocessing_folds.csv")
    results.to_csv(dest, index=False)
    print(results.groupby("variant")[["accuracy", "f1"]].mean())
    base, proposed = predictions["Temel"], predictions["Yolcu özellikleri"]
    gains, losses = sum(~base & proposed), sum(base & ~proposed)
    print("gains, losses, exact p", gains, losses, binomtest(gains, gains + losses).pvalue)


if __name__ == "__main__":
    main()
