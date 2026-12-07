import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import process_batch  # noqa: E402
import registry  # noqa: E402
import storage  # noqa: E402


@pytest.fixture
def con(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "CURRENT", tmp_path / "current.json")
    monkeypatch.setenv("SALARY_DB", str(tmp_path / "t.db"))
    c = storage.connect()
    process_batch.init(c)
    return c


def count(con, table, batch):
    return int(storage.read(con, f"SELECT COUNT(*) AS n FROM {table} WHERE batch_id = ?", (batch,))["n"][0])


def test_batch_is_idempotent(con):
    f = ROOT / "data" / "incoming" / "batch_01.csv"
    first = process_batch.process(con, f, allow_retrain=False)
    n = {t: count(con, t, "batch_01") for t in ["records", "predictions", "kpi_history", "monitoring"]}
    second = process_batch.process(con, f, allow_retrain=False)
    assert first["status"] == second["status"] == "принята"
    assert n == {t: count(con, t, "batch_01") for t in n}
    assert n["predictions"] == first["rows"]
    pcs = storage.read(con, "SELECT pc1, pc5, pcr_usd FROM predictions WHERE batch_id = 'batch_01'")
    assert pcs.notna().all().all()                                          # значения компонент (F-04)


def test_corrupted_batch_rejected(con):
    res = process_batch.process(con, ROOT / "data" / "demo" / "corrupted_batch.csv", allow_retrain=False)
    assert res["status"] == "отклонена"
    assert "Q2" in res["message"] and "Q6" in res["message"]
    assert count(con, "predictions", "corrupted_batch") == 0
    log = storage.read(con, "SELECT status FROM run_log")
    assert list(log["status"]) == ["отклонена"]


def test_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "CURRENT", tmp_path / "current.json")
    registry.CURRENT.write_text(json.dumps({"version": "v1", "band": [0.5, 2], "previous": None}))
    with pytest.raises(SystemExit):
        registry.rollback()
