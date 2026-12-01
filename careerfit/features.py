"""Train-only TF-IDF, frozen chunk-averaged MiniLM, and explicit pair features."""
import json
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from careerfit.config import MODEL_ID, MODEL_REVISION, MODELS
from careerfit.skills import extract_skills

FEATURE_NAMES = ["tfidf_cosine", "skill_coverage", "skill_jaccard", "word_overlap", "length_ratio"]


@lru_cache(maxsize=1)
def encoder(allow_download=False):
    from sentence_transformers import SentenceTransformer
    path = MODELS / "encoder"
    if not (path / "config.json").exists():
        if not allow_download:
            raise RuntimeError("Semantic encoder missing. Run: python -m careerfit.cli train")
        from huggingface_hub import snapshot_download
        revision = MODEL_REVISION
        snapshot_download(MODEL_ID, revision=revision, local_dir=path,
                          allow_patterns=["*.json", "*.txt", "*.safetensors", "1_Pooling/*"])
        (path / "careerfit_revision.json").write_text(json.dumps({"model_id": MODEL_ID, "revision": revision}))
    metadata_path = path / "careerfit_revision.json"
    if not metadata_path.exists() or json.loads(metadata_path.read_text()).get("revision") != MODEL_REVISION:
        raise RuntimeError("The local encoder revision does not match this application. Restore the pinned encoder and retrain the application models together.")
    return SentenceTransformer(str(path), device="cpu", local_files_only=True)


def embed(texts: list[str], allow_download=False) -> np.ndarray:
    model = encoder(allow_download)
    chunks, owners = [], []
    # 220 tokens fits within MiniLM's 256-token limit; 30-token overlap.
    for owner, text in enumerate(texts):
        ids = model.tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
        for start in range(0, max(1, len(ids)), 190):
            chunks.append(model.tokenizer.decode(ids[start:start+220], skip_special_tokens=True) or " ")
            owners.append(owner)
            if start + 220 >= len(ids):
                break
    vectors = model.encode(chunks, batch_size=64, normalize_embeddings=True, show_progress_bar=len(chunks)>200)
    result = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
    counts = np.zeros(len(texts), dtype=np.float32)
    for owner, vector in zip(owners, vectors):
        result[owner] += vector
        counts[owner] += 1
    result /= np.maximum(counts[:, None], 1)
    result /= np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-8)
    return result


def fit_vectorizer(resumes, jobs):
    return TfidfVectorizer(ngram_range=(1, 2), max_features=30000, min_df=2, sublinear_tf=True,
                           stop_words="english", strip_accents="unicode").fit(sorted(set(resumes) | set(jobs)))


def pair_features(resumes, jobs, vectorizer, semantic=None):
    r, j = vectorizer.transform(resumes), vectorizer.transform(jobs)
    cosine = np.asarray(r.multiply(j).sum(axis=1)).ravel()
    rows = []
    for i, (resume, job) in enumerate(zip(resumes, jobs)):
        rs, js = set(extract_skills(resume)), set(extract_skills(job))
        rw, jw = set(resume.lower().split()), set(job.lower().split())
        rows.append([cosine[i], len(rs & js)/max(len(js), 1), len(rs & js)/max(len(rs | js), 1),
                     len(rw & jw)/max(len(jw), 1), min(len(resume), len(job))/max(len(resume), len(job), 1)])
    features = np.asarray(rows, dtype=np.float32)
    if semantic is not None:
        features = np.column_stack([features, semantic])
    return features
