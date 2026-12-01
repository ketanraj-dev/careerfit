"""Reproducible two-model experiment with validation selection and untouched test evaluation."""
import hashlib
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.dummy import DummyClassifier

from careerfit.config import DATA, LABELS, MODELS, ROOT, SEED
from careerfit.features import FEATURE_NAMES, embed, fit_vectorizer, pair_features


def metric_report(y, probabilities, classes):
    pred = np.asarray(classes)[probabilities.argmax(axis=1)]
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
            "log_loss": float(log_loss(y, probabilities, labels=classes)),
            "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist(),
            "per_class": classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)}


def train():
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    MODELS.mkdir(exist_ok=True)
    frames = {s: pd.read_json(DATA / "processed" / f"{s}.jsonl", lines=True) for s in ("train", "validation", "test")}
    profile = json.loads((DATA / "data_profile.json").read_text())
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(frames["train"]), 1)), frames["train"].label)
    majority = metric_report(frames["test"].label, dummy.predict_proba(np.zeros((len(frames["test"]), 1))), dummy.classes_)
    run_key = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = MODELS / run_key
    run_dir.mkdir()
    start = time.perf_counter()
    vectorizer = fit_vectorizer(frames["train"].resume_text, frames["train"].job_description_text)
    all_texts = sorted(set(t for frame in frames.values() for c in ("resume_text", "job_description_text") for t in frame[c]))
    print(f"Encoding {len(all_texts)} unique documents with frozen MiniLM ...", flush=True)
    vectors = embed(all_texts, allow_download=True)
    lookup = {text: vector for text, vector in zip(all_texts, vectors)}
    catalog = json.loads((DATA / "processed" / "jobs.json").read_text())
    np.save(run_dir / "job_embeddings.npy", np.vstack([lookup[j["description"]] for j in catalog]))
    features = {}
    for split, frame in frames.items():
        semantic = np.array([float(lookup[r] @ lookup[j]) for r,j in zip(frame.resume_text, frame.job_description_text)])
        features[split] = pair_features(frame.resume_text.tolist(), frame.job_description_text.tolist(), vectorizer, semantic)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("CareerFit-resume-job-fit")
    client = mlflow.MlflowClient()
    entries = []
    for version, name, semantic in [("v1", "TF-IDF baseline", False), ("v2", "MiniLM semantic hybrid", True)]:
        print(f"Fitting {name} ...", flush=True)
        x = {s: a if semantic else a[:, :5] for s,a in features.items()}
        # Same classifier family isolates the semantic feature's contribution.
        candidates = [("logistic", make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED))),
                      ("gradient_boosting", HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, l2_regularization=5.0, learning_rate=0.07, random_state=SEED, class_weight="balanced"))]
        trials=[]
        for classifier, estimator in candidates:
            estimator.fit(x["train"], frames["train"].label)
            val=metric_report(frames["validation"].label, estimator.predict_proba(x["validation"]), estimator.classes_)
            trials.append((val["macro_f1"], classifier, estimator, val))
        _, classifier, estimator, validation = max(trials, key=lambda z:z[0])
        # Test is evaluated only AFTER hyperparameter/model selection on validation.
        test = metric_report(frames["test"].label, estimator.predict_proba(x["test"]), estimator.classes_)
        target = run_dir / version
        target.mkdir()
        bundle = {"version": version, "name": name, "vectorizer": vectorizer, "classifier": estimator, "semantic": semantic,
                  "feature_names": FEATURE_NAMES + (["semantic_cosine"] if semantic else []), "run_key": run_key}
        artifact = target / "bundle.joblib"
        joblib.dump(bundle, artifact)
        with mlflow.start_run(run_name=f"{version}-{run_key}") as run:
            mlflow.log_params({"version": version, "classifier": classifier, "encoder": "all-MiniLM-L6-v2" if semantic else "none", "seed": SEED,
                               "split": "resume-grouped", "train_rows": len(frames["train"]), "dataset_sha256": profile["dataset_sha256"], "feature_count": x["train"].shape[1]})
            mlflow.log_metrics({f"validation_{k}": validation[k] for k in ("accuracy", "macro_f1", "log_loss")})
            mlflow.log_metrics({f"test_{k}": test[k] for k in ("accuracy", "macro_f1", "log_loss")})
            mlflow.log_artifact(str(artifact), artifact_path="application_bundle")
            mlflow.log_artifact(str(DATA / "data_profile.json"))
            # Only trust the tree predictor type created by this training process.
            trusted = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"] if classifier == "gradient_boosting" else []
            info = mlflow.sklearn.log_model(estimator, name="feature_classifier", signature=infer_signature(x["train"][:5], estimator.predict(x["train"][:5])), skops_trusted_types=trusted)
            registered = mlflow.register_model(info.model_uri, f"CareerFit-{version}")
            client.set_registered_model_alias(f"CareerFit-{version}", "candidate", registered.version)
            entry = {"version": version, "name": name, "classifier": classifier, "semantic": semantic, "run_id": run.info.run_id,
                     "mlflow_model_name": f"CareerFit-{version}", "mlflow_model_version": str(registered.version),
                     "bundle": str(artifact.relative_to(ROOT)), "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                     "validation": validation, "test": test,
                     "validation_trials": [{"classifier": t[1], "macro_f1": t[0]} for t in trials]}
            entries.append(entry)
    champion = max(entries, key=lambda m:m["validation"]["macro_f1"])
    client.set_registered_model_alias(champion["mlflow_model_name"], "champion", champion["mlflow_model_version"])
    reference = {"resume_length": frames["train"].resume_text.str.len().tolist(),
                 "job_length": frames["train"].job_description_text.str.len().tolist(),
                 "tfidf_cosine": features["train"][:, 0].tolist(), "skill_coverage": features["train"][:, 1].tolist()}
    registry = {"run_key": run_key, "created_utc": datetime.now(timezone.utc).isoformat(), "champion": champion["version"],
                "selection_rule": "Highest validation macro-F1, never test score", "models": entries,
                "dataset": profile, "majority_baseline": majority, "training_seconds": round(time.perf_counter()-start, 2)}
    (MODELS / "reference.json").write_text(json.dumps(reference))
    (run_dir / "registry.json").write_text(json.dumps(registry, indent=2))
    temp = MODELS / "registry.tmp"
    temp.write_text(json.dumps(registry, indent=2))
    temp.replace(MODELS / "registry.json")
    print(json.dumps({"champion": champion["version"], "models": [{"version":m["version"], "validation_f1":m["validation"]["macro_f1"], "test_f1":m["test"]["macro_f1"]} for m in entries]}, indent=2))
    return registry
