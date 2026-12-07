import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import api  # noqa: E402
import registry  # noqa: E402

PROFILE = {"country": "Germany", "work_exp": 10, "years_code": 14, "age": "25-34", "edu_level": 4,
           "org_size": 300, "remote": "свободный график", "manager": False,
           "languages": ["Python", "Go"], "dev_type": "Developer, back-end"}


@pytest.fixture(scope="session", autouse=True)
def pcr_v1():
    """Линейная модель v1 создается командой init; для тестов API создаем ее, если хранилища нет."""
    f = registry.MODELS / "pcr_v1.joblib"
    if not f.exists():
        import joblib
        from features import NUM
        from interpret import fit_pcr
        from monitor import COLS, train_records
        joblib.dump(fit_pcr(train_records(), NUM, COLS), f)


@pytest.fixture
def client(tmp_path, monkeypatch):
    cur = tmp_path / "current.json"
    cur.write_text(json.dumps({"version": "v1", "file": "models/model_v1.joblib", "band": [0.575, 1.896],
                               "since": "test", "previous": None}))
    monkeypatch.setattr(registry, "CURRENT", cur)
    monkeypatch.setenv("SALARY_DB", str(tmp_path / "empty.db"))
    api._cache.clear()
    return TestClient(api.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_version"] == "v1"


def test_predict_band(client):
    r = client.post("/predict", json=PROFILE)
    assert r.status_code == 200
    d = r.json()
    assert d["band_usd"][0] < d["prediction_usd"] < d["band_usd"][1]
    assert 30_000 < d["prediction_usd"] < 200_000
    assert not d["low_accuracy"]
    assert list(d["components"]) == ["PC1", "PC2", "PC3", "PC4", "PC5"]
    assert len(d["explanation"]) == 3 and d["linear_model_usd"] > 0          # линейная модель (C-02)


@pytest.mark.parametrize("bad", [{"work_exp": -5}, {"age": "17"}, {"org_size": 42}, {"country": ""},
                                 {"edu_level": 9}])
def test_predict_rejects_bad_input(client, bad):
    r = client.post("/predict", json={**PROFILE, **bad})
    assert r.status_code == 422


def test_unknown_country_marked(client):
    d = client.post("/predict", json={**PROFILE, "country": "Atlantis"}).json()
    assert d["low_accuracy"]


def test_same_prediction_as_batch_model(client):
    """API и сценарий обработки порции используют один файл модели."""
    model, _ = registry.load_current()
    row = api.to_row(api.Profile(**PROFILE))
    expected = round(float(10 ** model.predict(row)[0]), 0)
    assert client.post("/predict", json=PROFILE).json()["prediction_usd"] == expected


def test_metrics_without_storage(client):
    assert client.get("/metrics").status_code == 404
