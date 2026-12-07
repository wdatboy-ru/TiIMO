"""Замер времени ответа API (требование N-02: p95 не больше 300 мс).

Сервер должен быть запущен: uvicorn api:app --app-dir src --port 8000
Запуск: python src/bench_api.py [число запросов]
"""
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8000"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300


def profiles(n):
    """Профили из тестовой выборки ПР4, чтобы запросы были разными и реальными."""
    d = pd.read_parquet(ROOT / "data" / "features" / "initial.parquet").sample(n, random_state=0)
    ages = {21: "18-24", 29.5: "25-34", 39.5: "35-44", 49.5: "45-54", 59.5: "55-64", 67: "65+"}
    for r in d.itertuples():
        p = {"country": r.country, "work_exp": float(r.work_exp) if r.work_exp == r.work_exp else 5.0}
        if r.age in ages:
            p["age"] = ages[r.age]
        if r.org_size_log == r.org_size_log:
            p["org_size"] = int(round(10 ** r.org_size_log))
        if isinstance(r.dev_type, str):
            p["dev_type"] = r.dev_type
        yield p


def main():
    times, codes = [], []
    with httpx.Client(base_url=URL, timeout=10) as c:
        c.get("/health")
        for p in profiles(N):
            t0 = time.perf_counter()
            r = c.post("/predict", json=p)
            times.append((time.perf_counter() - t0) * 1000)
            codes.append(r.status_code)
        t0 = time.perf_counter()
        c.get("/metrics")
        metrics_ms = (time.perf_counter() - t0) * 1000
    t = np.array(times)
    res = {"requests": N, "ok": int(sum(c_ == 200 for c_ in codes)), "p50_ms": round(float(np.percentile(t, 50)), 1),
           "p95_ms": round(float(np.percentile(t, 95)), 1), "max_ms": round(float(t.max()), 1),
           "metrics_ms": round(metrics_ms, 1)}
    out = ROOT / "reports" / "system"
    out.mkdir(parents=True, exist_ok=True)
    (out / "api_latency.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(res)


if __name__ == "__main__":
    main()
