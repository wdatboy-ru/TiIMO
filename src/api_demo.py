"""Обращения к работающему API для отчета ПР5 и проверка замены и отката модели.

Сервер должен быть запущен: uvicorn api:app --app-dir src --port 8000
Запуск: python src/api_demo.py  ->  reports/system/api_demo.json
"""
import json
import subprocess
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
P = {"country": "Germany", "work_exp": 10, "years_code": 14, "age": "25-34", "edu_level": 4, "org_size": 300,
     "remote": "свободный график", "manager": False, "languages": ["Python", "Go"], "dev_type": "Developer, back-end"}


def reg(*args):
    return subprocess.run([PY, str(ROOT / "src" / "registry.py"), *args], capture_output=True, text=True).stdout


def main():
    c = httpx.Client(base_url="http://127.0.0.1:8000", timeout=10)
    out = {"health": c.get("/health").json(), "predict": c.post("/predict", json=P).json()}
    r = c.post("/predict", json={"country": "Germany", "work_exp": -3})
    out["predict_bad"] = {"status": r.status_code, "detail": r.json()["detail"][0]}
    out["predict_atlantis"] = c.post("/predict", json={**P, "country": "Atlantis"}).json()
    start = json.loads((ROOT / "models" / "current.json").read_text())["version"]
    other = sorted(p.stem.split("_")[1] for p in (ROOT / "models").glob("model_v*.json") if p.stem.split("_")[1] != start)[0]
    reg("use", other)                                   # ручная замена действующей модели
    out["after_use_health"] = c.get("/health").json()
    out["after_use_predict"] = c.post("/predict", json=P).json()
    reg("rollback")                                     # откат к прежней версии
    out["after_rollback_health"] = c.get("/health").json()
    out["after_rollback_predict"] = c.post("/predict", json=P).json()
    m = c.get("/metrics").json()
    out["metrics"] = {k: m[k] for k in ["batch", "model_version", "alerts"]}
    out["metrics"]["kpi_sample"] = {k: m["kpi"][k] for k in ["median_usd", "n_with_salary", "under_share",
                                                            "exp_premium", "pca_var_k", "model_mae", "pcr_mae"]}
    (ROOT / "reports" / "system" / "api_demo.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: (v.get("model_version") if isinstance(v, dict) else v) for k, v in out.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
