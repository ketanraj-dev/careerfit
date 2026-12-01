"""Shared inference layer used by API and CLI, with verified local artifacts."""
import hashlib
import json
import time
from functools import lru_cache

import joblib
import numpy as np

from careerfit.config import DATA, MODELS, ROOT
from careerfit.data import redact
from careerfit.features import embed, pair_features
from careerfit.monitor import record_prediction
from careerfit.skills import skill_gap


class MatchingService:
    def __init__(self):
        path=MODELS / "registry.json"
        if not path.exists():
            raise RuntimeError("Models are not trained. Run: python -m careerfit.cli pipeline")
        self.registry=json.loads(path.read_text())
        self.bundles={}
        for model in self.registry["models"]:
            artifact=ROOT / model["bundle"]
            if hashlib.sha256(artifact.read_bytes()).hexdigest() != model["sha256"]:
                raise RuntimeError("Model checksum mismatch. Re-train rather than loading an altered artifact.")
            self.bundles[model["version"]]=joblib.load(artifact)
        jobs_path=DATA / "processed" / "jobs.json"
        self.jobs=json.loads(jobs_path.read_text()) if jobs_path.exists() else []
        embeddings=MODELS / self.registry["run_key"] / "job_embeddings.npy"
        self.job_embeddings=np.load(embeddings) if embeddings.exists() else None

    @lru_cache(maxsize=512)
    def _job_vector(self, text):
        return embed([text])[0]

    def predict(self, resume, jobs, version=None, semantic_vectors=None):
        version=version or self.registry["champion"]
        if version not in self.bundles:
            raise ValueError("Choose model v1 or v2.")
        bundle=self.bundles[version]
        resume=redact(resume)
        jobs=[redact(j) for j in jobs]
        semantic=None
        if bundle["semantic"]:
            resume_vector=embed([resume])[0]
            job_vectors=semantic_vectors if semantic_vectors is not None else np.vstack([self._job_vector(j) for j in jobs])
            semantic=job_vectors @ resume_vector
        x=pair_features([resume]*len(jobs), jobs, bundle["vectorizer"], semantic)
        probabilities=bundle["classifier"].predict_proba(x)
        return version, bundle, x, probabilities

    def match(self, resume, job, version=None, record=True):
        start=time.perf_counter()
        version,bundle,x,probabilities=self.predict(resume,[job],version)
        values={str(label): float(prob) for label,prob in zip(bundle["classifier"].classes_,probabilities[0])}
        score=100*(values.get("Good Fit",0)+0.5*values.get("Potential Fit",0))
        gap=skill_gap(redact(resume), redact(job))
        latency=(time.perf_counter()-start)*1000
        numeric={"resume_length": len(redact(resume)), "job_length": len(redact(job)), "tfidf_cosine": float(x[0,0]), "skill_coverage": float(x[0,1])}
        if record:
            record_prediction(version,score,latency,numeric)
        return {"model_version":version,"model_name":bundle["name"],"fit_score":round(score,1),"predicted_label":max(values,key=values.get),
                "probabilities":values,"lexical_similarity":round(float(x[0,0])*100,1),
                "semantic_similarity":round(float(x[0,-1])*100,1) if bundle["semantic"] else None,
                "latency_ms":round(latency,2),"skills":gap,
                "score_explanation":"Fit index = 100 × [P(Good Fit) + 0.5 × P(Potential Fit)]. This is a model ranking aid, not a probability of getting hired."}

    def rank(self,resume,version=None,top_k=5):
        if not self.jobs:
            raise ValueError("No local job catalog is available. Re-run data preparation.")
        start=time.perf_counter()
        version,bundle,x,probabilities=self.predict(resume,[j["description"] for j in self.jobs],version,self.job_embeddings)
        weights=np.array([1.0 if c=="Good Fit" else 0.5 if c=="Potential Fit" else 0.0 for c in bundle["classifier"].classes_])
        scores=probabilities @ weights * 100
        result=[]
        for index in np.argsort(-scores)[:top_k]:
            job=self.jobs[int(index)]
            result.append({"job_id":job["id"],"title":job["title"],"description":job["description"],"fit_score":round(float(scores[index]),1),
                           "predicted_label":str(bundle["classifier"].classes_[probabilities[index].argmax()]),
                           "skills":skill_gap(redact(resume),job["description"])})
        # Catalog ranking is not an independent batch of new observations; log only the top pair.
        best=int(np.argmax(scores))
        record_prediction(version,float(scores[best]),(time.perf_counter()-start)*1000,
                          {"resume_length":len(redact(resume)),"job_length":len(self.jobs[best]["description"]),"tfidf_cosine":float(x[best,0]),"skill_coverage":float(x[best,1])})
        return {"model_version":version,"catalog_size":len(self.jobs),"matches":result,"catalog_note":"Historical benchmark descriptions; these are not live vacancies. Titles are snippets from source text."}
