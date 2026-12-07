"""Программный интерфейс системы (ПР5).

    GET  /health   — состояние сервиса и версия действующей модели
    POST /predict  — оценка дохода и «вилка» для одного профиля
    GET  /metrics  — показатели и предупреждения по последней принятой порции

Запуск: uvicorn api:app --app-dir src --port 8000   (документация: /docs)
Модель берется из того же models/current.json, что и в process_batch.py, поэтому
прогноз по одному профилю и по порции делает одна и та же версия.
"""
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent))
import registry  # noqa: E402
import storage  # noqa: E402
from eda import AGE  # noqa: E402
from features import LANGS  # noqa: E402
from monitor import component_scores, pca_reference, train_records  # noqa: E402
from interpret import explain  # noqa: E402

app = FastAPI(title="Оценка дохода ИТ-специалиста", version="1.0")
AGES = {k.split()[0] if k[0].isdigit() and "-" in k else "65+": v for k, v in AGE.items()}
REMOTE = {"офис": 0, "гибрид, больше в офисе": 1, "свободный график": 2, "удаленно": 3}
_cache = {}


def current_model():
    """Модель перечитывается, если сменился указатель current.json (замена или откат)."""
    mtime = registry.CURRENT.stat().st_mtime
    if _cache.get("mtime") != mtime:
        model, info = registry.load_current()
        known = set(model["prep"].named_transformers_["country"].named_steps["index"].index_)
        pca, _ = pca_reference(model, train_records())
        _cache.update(mtime=mtime, model=model, info=info, known=known, pca=pca,
                      pcr=registry.load_pcr(info["version"]))
    return _cache["model"], _cache["info"], _cache["known"]


class Profile(BaseModel):
    country: str = Field(min_length=2, max_length=80, examples=["Germany"])
    work_exp: float = Field(ge=0, le=60, description="лет опыта работы")
    years_code: float | None = Field(None, ge=0, le=60, description="лет программирования")
    age: Literal["18-24", "25-34", "35-44", "45-54", "55-64", "65+"] | None = None
    edu_level: int | None = Field(None, ge=0, le=5, description="0 школа … 3 бакалавр, 4 магистр, 5 PhD")
    org_size: Literal[1, 10, 60, 300, 750, 3000, 7500, 15000] | None = Field(None, description="сотрудников")
    remote: Literal["офис", "гибрид, больше в офисе", "свободный график", "удаленно"] | None = None
    manager: bool | None = None
    languages: list[str] = Field(default_factory=list, max_length=60, examples=[["Python", "Go"]])
    dev_type: str | None = Field(None, examples=["Developer, back-end"])


class Prediction(BaseModel):
    model_version: str
    prediction_usd: float
    band_usd: tuple[float, float]
    low_accuracy: bool
    components: dict[str, float]
    linear_model_usd: float
    explanation: list[dict]
    note: str


def to_row(p: Profile):
    langs = p.languages
    row = {"response_id": 0, "country": p.country, "dev_type": p.dev_type, "work_exp": p.work_exp,
           "years_code": p.years_code, "age": AGES.get(p.age) if p.age else np.nan,
           "edu_level": p.edu_level, "org_size_log": np.log10(p.org_size) if p.org_size else np.nan,
           "remote": REMOTE.get(p.remote) if p.remote else np.nan,
           "manager": float(p.manager) if p.manager is not None else np.nan,
           "n_languages": float(len(langs)) if langs else np.nan}
    for name, lang in LANGS.items():
        row[name] = float(lang in langs) if langs else np.nan
    return pd.DataFrame([row]).astype({c: float for c in row if c not in ("country", "dev_type")})


@app.get("/health")
def health():
    _, info, _ = current_model()
    return {"status": "ok", "model_version": info["version"], "since": info["since"],
            "db": str(storage.db_path()), "db_exists": storage.db_path().exists()}


@app.post("/predict", response_model=Prediction)
def predict(p: Profile):
    model, info, known = current_model()
    row = to_row(p)
    pred = float(10 ** model.predict(row)[0])
    z = component_scores(model, _cache["pca"], row)[0]
    pcr_usd, expl = explain(_cache["pcr"], row)
    lo, hi = info["band"]
    low = p.country not in known
    note = ("страна с малым числом анкет в обучении, прогноз по группе «Другие»" if low
            else "вилка накрывает 80 % фактических доходов похожих профилей")
    return Prediction(model_version=info["version"], prediction_usd=round(pred, 0),
                      band_usd=(round(pred * lo, 0), round(pred * hi, 0)), low_accuracy=low,
                      components={f"PC{i + 1}": round(float(v), 3) for i, v in enumerate(z)},
                      linear_model_usd=round(float(pcr_usd[0]), 0), explanation=expl[0], note=note)


@app.get("/metrics")
def metrics():
    if not storage.db_path().exists():
        raise HTTPException(404, "хранилище не создано: выполните process_batch.py init")
    con = storage.connect()
    last = storage.read(con, "SELECT batch_id, loaded_at, model_version FROM batches "
                             "WHERE status = 'принята' ORDER BY loaded_at DESC, rowid DESC LIMIT 1")
    if last.empty:
        raise HTTPException(404, "еще нет принятых порций")
    b = last["batch_id"][0]
    kpi = storage.read(con, "SELECT kpi, value FROM kpi_history WHERE batch_id = ?", (b,))
    mon = storage.read(con, "SELECT level, metric, value, status, reaction FROM monitoring "
                            "WHERE batch_id = ? AND status != 'норма'", (b,))
    return {"batch": b, "loaded_at": last["loaded_at"][0], "model_version": last["model_version"][0],
            "kpi": {k: round(v, 4) for k, v in zip(kpi["kpi"], kpi["value"])},
            "alerts": mon.to_dict("records")}
