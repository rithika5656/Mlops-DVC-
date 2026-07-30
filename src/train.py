import argparse
import json
import os
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
METRICS_DIR = PROJECT_ROOT / "metrics"
MODELS_DIR = PROJECT_ROOT / "models"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an Iris classifier with MLflow")
    parser.add_argument("--data-path", type=str, default=str(PROJECT_ROOT / "data" / "iris.csv"))
    parser.add_argument("--model-path", type=str, default=str(MODELS_DIR / "model.pkl"))
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    data_path = Path(args.data_path)
    model_path = Path(args.model_path)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    mlruns_dir = (PROJECT_ROOT / "mlruns").resolve()
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.as_uri())
    mlflow.set_experiment("iris-random-forest")

    df = pd.read_csv(data_path)
    X = df.drop(columns=["target", "species"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        random_state=args.random_state,
    )

    with mlflow.start_run(run_name=f"rf_n_estimators_{args.n_estimators}") as run:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        mlflow.log_param("n_estimators", args.n_estimators)
        mlflow.log_param("test_size", args.test_size)
        mlflow.log_param("random_state", args.random_state)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.sklearn.log_model(model, artifact_path="model")

        print(f"MLflow run id: {run.info.run_id}")
        print(f"Accuracy: {accuracy:.4f}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with (METRICS_DIR / "accuracy.json").open("w", encoding="utf-8") as fp:
        json.dump({"accuracy": round(float(accuracy), 6)}, fp)

    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()
