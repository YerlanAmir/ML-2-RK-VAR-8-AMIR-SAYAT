import os

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

from app.features import cluster_matrix, model_matrix

MIN_GROUP_SIZE = 10
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "models", "current"))
BUNDLE = joblib.load(os.path.join(MODEL_DIR, "bundle.joblib"))

app = FastAPI(title="Campus Fingerprints API", version=BUNDLE["version"],
              description="Group-level early-warning statistics. Never returns individual predictions.")


class Student(BaseModel):
    clicks_total: float = Field(..., ge=0)
    active_days: float = Field(..., ge=0, le=91)
    clicks_per_day: float = Field(..., ge=0)
    first_day: float = Field(..., ge=-30, le=61)
    share_forum: float = Field(..., ge=0, le=1)
    share_quiz: float = Field(..., ge=0, le=1)
    share_content: float = Field(..., ge=0, le=1)
    share_resource: float = Field(..., ge=0, le=1)
    share_nav: float = Field(..., ge=0, le=1)
    n_submitted: float = Field(..., ge=0)
    mean_score: float = Field(..., ge=0, le=100)
    late_rate: float = Field(..., ge=0, le=1)
    num_of_prev_attempts: int = Field(0, ge=0, le=10)
    studied_credits: float = Field(60, ge=0, le=700)

    @model_validator(mode="after")
    def shares_sum_to_at_most_one(self):
        s = self.share_forum + self.share_quiz + self.share_content + self.share_resource + self.share_nav
        if s > 1.0001:
            raise ValueError(f"activity shares sum to {s:.3f} > 1")
        return self


class GroupRequest(BaseModel):
    group_name: str = Field("group", max_length=100)
    students: list[Student] = Field(..., min_length=MIN_GROUP_SIZE, max_length=100_000)


class GroupResponse(BaseModel):
    group_name: str
    n_students: int
    cluster_distribution: dict[str, float]
    mean_risk: float
    share_above_threshold: float
    model_version: str
    note: str


@app.get("/health")
def health():
    return {"status": "ok", "model_version": BUNDLE["version"], "min_group_size": MIN_GROUP_SIZE}


@app.post("/predict", response_model=GroupResponse)
def predict(req: GroupRequest):
    df = pd.DataFrame([s.model_dump() for s in req.students])
    clusters = BUNDLE["kmeans"].predict(BUNDLE["scaler"].transform(cluster_matrix(df)))
    risk = BUNDLE["clf"].predict_proba(model_matrix(df))[:, 1]
    k = len(BUNDLE["cluster_names"])
    counts = np.bincount(clusters, minlength=k) / len(df)
    dist = {BUNDLE["cluster_names"][i]: round(float(counts[i]), 4) for i in range(k)}
    return GroupResponse(group_name=req.group_name, n_students=len(df), cluster_distribution=dist,
                         mean_risk=round(float(risk.mean()), 4),
                         share_above_threshold=round(float((risk >= BUNDLE["threshold"]).mean()), 4),
                         model_version=BUNDLE["version"],
                         note="Group-level statistics for planning support only. Not for decisions about individuals.")
