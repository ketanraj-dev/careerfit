"""Numeric-only inference telemetry and reference-versus-current feature drift."""
import json
import sqlite3
from datetime import datetime, timezone

import numpy as np
from scipy.stats import ks_2samp

from careerfit.config import MODELS, RUNTIME, SEED

FEATURES = ("resume_length", "job_length", "tfidf_cosine", "skill_coverage")


def connection():
    RUNTIME.mkdir(exist_ok=True)
    db = sqlite3.connect(RUNTIME / "telemetry.db", timeout=15)
    db.execute("CREATE TABLE IF NOT EXISTS predictions (timestamp TEXT, version TEXT, score REAL, latency_ms REAL, resume_length REAL, job_length REAL, tfidf_cosine REAL, skill_coverage REAL)")
    return db


def record_prediction(version, score, latency, features):
    with connection() as db:
        db.execute("INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                   (datetime.now(timezone.utc).isoformat(), version, score, latency, *(float(features[k]) for k in FEATURES)))


def calculate_drift(reference: dict, current: dict, min_samples=30):
    n = min((len(current.get(k, [])) for k in FEATURES), default=0)
    if n < min_samples:
        return {"status": "insufficient_data", "samples": n, "minimum_samples": min_samples, "features": [], "note": "Collect at least 30 scored pairs before interpreting feature drift."}
    results=[]
    for key in FEATURES:
        ref, cur = np.asarray(reference[key], dtype=float), np.asarray(current[key], dtype=float)
        stat, p = ks_2samp(ref, cur)
        # Bonferroni correction across the four monitored features plus effect-size guard.
        results.append({"feature": key, "ks_statistic": float(stat), "p_value": float(p), "reference_mean": float(ref.mean()),
                        "current_mean": float(cur.mean()), "drift": bool(p < 0.01/len(FEATURES) and stat > 0.20)})
    return {"status": "drift_detected" if any(r["drift"] for r in results) else "stable", "samples": n,
            "minimum_samples": min_samples, "features": results,
            "note": "Feature drift indicates changed input distributions. It does not establish reduced matching accuracy without new labels. Repeated jobs and pairs can make observations dependent."}


def monitoring_snapshot():
    with connection() as db:
        rows = db.execute("SELECT version, score, latency_ms, resume_length, job_length, tfidf_cosine, skill_coverage FROM predictions ORDER BY rowid DESC LIMIT 500").fetchall()
        total = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    current = {k: [row[i+3] for row in rows] for i,k in enumerate(FEATURES)}
    reference_path = MODELS / "reference.json"
    drift = calculate_drift(json.loads(reference_path.read_text()), current) if reference_path.exists() else {"status": "not_trained", "features": [], "samples": len(rows)}
    return {"total_predictions": total, "window_size": len(rows), "mean_latency_ms": round(float(np.mean([r[2] for r in rows])), 2) if rows else 0,
            "mean_fit_score": round(float(np.mean([r[1] for r in rows])), 2) if rows else 0,
            "versions": {v: sum(r[0] == v for r in rows) for v in ("v1", "v2")}, "drift": drift,
            "privacy": "Stored: timestamps, model versions and numeric features only. Uploaded files and text are not persisted."}


def drift_demo():
    path = MODELS / "reference.json"
    if not path.exists():
        raise RuntimeError("Train the models before running the drift demonstration.")
    reference = json.loads(path.read_text())
    rng=np.random.default_rng(SEED)
    baseline={k: rng.choice(v, size=80, replace=True).tolist() for k,v in reference.items()}
    shifted={"resume_length": [50000.0]*80, "job_length": [100.0]*80, "tfidf_cosine": [0.99]*80, "skill_coverage": [1.0]*80}
    return {"simulation": True, "stored_in_live_telemetry": False, "baseline": calculate_drift(reference, baseline), "shifted": calculate_drift(reference, shifted)}
