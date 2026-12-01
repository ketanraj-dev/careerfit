"""Download public benchmark files, validate, redact, and split by resume identity.

The uploader does not document a data license or verified label provenance.
We download on demand for this local educational experiment; raw data is not
included in the submission archive. See docs/DATA_CARD.md.
"""
import hashlib
import json
import re
import urllib.request
from datetime import datetime, timezone

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from careerfit.config import DATA, LABELS, SEED

SOURCE = "cnamuangtoun/resume-job-description-fit"
SOURCE_REVISION = "08978e21714984bb417547d2c0f9b477f5298163"
SOURCE_HASHES = {"train": "b86fa488a21258015de1750633a9ac410f701ff96bf533f68978dbe3adec6d40",
                 "test": "f3c48f4cc3559bf192ebb9c241a30c601b5b8b3eee6f1656dd4d26dfd4b0887a"}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def redact(text: str) -> str:
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", " [EMAIL] ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " [URL] ", text)
    text = re.sub(r"(?<!\w)(?:\+?\d[\d ()\-.]{8,}\d)(?!\w)", " [PHONE] ", text)
    return re.sub(r"\s+", " ", text).strip()


def download() -> dict:
    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    revision = SOURCE_REVISION
    files = {}
    for split in ("train", "test"):
        url = f"https://huggingface.co/datasets/{SOURCE}/resolve/{revision}/{split}.csv"
        target = raw / f"{split}.csv"
        if not target.exists():
            temp = target.with_suffix(".download")
            print(f"Downloading {split}.csv ...", flush=True)
            with urllib.request.urlopen(url, timeout=180) as response, temp.open("wb") as out:
                while block := response.read(1024 * 1024):
                    out.write(block)
            temp.replace(target)
        checksum = hashlib.sha256(target.read_bytes()).hexdigest()
        if checksum != SOURCE_HASHES[split]:
            raise ValueError(f"Source checksum mismatch for {split}.csv. Preserve the file for inspection and download the pinned revision again.")
        files[split] = {"url": url, "sha256": checksum, "bytes": target.stat().st_size}
    manifest = {"dataset": SOURCE, "revision": revision, "retrieved_utc": datetime.now(timezone.utc).isoformat(), "files": files,
                "license": "Not specified by uploader", "label_provenance": "Not documented by uploader"}
    (DATA / "source_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def prepare() -> dict:
    frames = [pd.read_csv(DATA / "raw" / f"{s}.csv") for s in ("train", "test")]
    df = pd.concat(frames, ignore_index=True)
    required = ["resume_text", "job_description_text", "label"]
    if not set(required).issubset(df.columns):
        raise ValueError(f"Dataset must contain {required}; got {list(df.columns)}")
    total = len(df)
    df = df[required].dropna().copy()
    for col in required[:2]:
        # Group on normalized full source identity BEFORE redaction and truncation.
        df[col] = df[col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    if not set(df.label).issubset(LABELS):
        raise ValueError("Unexpected labels in source data")
    df = df[(df.resume_text.str.len() >= 80) & (df.job_description_text.str.len() >= 80)]
    conflicting = df.groupby(required[:2]).label.nunique()
    conflicts = set(conflicting[conflicting > 1].index)
    df = df[~df.set_index(required[:2]).index.isin(conflicts)]
    df = df.drop_duplicates(required[:2]).reset_index(drop=True)
    df["resume_group"] = df.resume_text.str.lower().map(digest)
    for col in required[:2]:
        df[col] = df[col].map(redact)
    # Redacted duplicate resumes must also stay in one split.
    df["resume_group"] = df.resume_text.str.lower().map(digest)
    train_idx, other_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED).split(df, groups=df.resume_group))
    other = df.iloc[other_idx]
    val_i, test_i = next(GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED).split(other, groups=other.resume_group))
    splits = {"train": df.iloc[train_idx], "validation": other.iloc[val_i], "test": other.iloc[test_i]}
    out = DATA / "processed"
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        if set(frame.label) != set(LABELS):
            raise ValueError(f"Split {name} is missing a class")
        frame.to_json(out / f"{name}.jsonl", orient="records", lines=True)
    groups = {k: set(v.resume_group) for k, v in splits.items()}
    assert not (groups["train"] & groups["validation"] or groups["train"] & groups["test"] or groups["validation"] & groups["test"])
    jobs = df[["job_description_text"]].drop_duplicates().reset_index(drop=True)
    catalog = []
    for i, row in jobs.iterrows():
        text = row.job_description_text
        catalog.append({"id": digest(text)[:12], "title": re.split(r"[.!?\n]", text[:140])[0][:85] or f"Benchmark job {i+1}", "description": text})
    (out / "jobs.json").write_text(json.dumps(catalog, indent=2))
    stats = {"source_rows": total, "usable_rows": len(df), "removed_rows": total-len(df), "conflicting_pairs_removed": len(conflicts),
             "unique_resumes": df.resume_group.nunique(), "unique_jobs": len(jobs), "seed": SEED,
             "split_strategy": "70/15/15 resume-grouped random split; source splits pooled to remove resume overlap",
             "resume_overlap_across_splits": 0,
             "splits": {k: {"rows": len(v), "resumes": v.resume_group.nunique(), "labels": v.label.value_counts().to_dict()} for k,v in splits.items()},
             "job_overlap_train_test": len(set(splits["train"].job_description_text) & set(splits["test"].job_description_text)),
             "dataset_sha256": digest(df[required].to_json(orient="records"))}
    (DATA / "data_profile.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return stats
