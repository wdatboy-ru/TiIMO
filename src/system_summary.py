"""Сводка прогона системы для отчета ПР5: reports/system/summary.json.

Запуск после обработки порций: python src/system_summary.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import registry  # noqa: E402
import storage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    con = storage.connect()
    q = lambda sql, *a: storage.read(con, sql, a).to_dict("records")  # noqa: E731
    res = {"batches": q("SELECT * FROM batches ORDER BY loaded_at, rowid"),
           "kpi": q("SELECT batch_id, kpi, value, model_version FROM kpi_history"),
           "monitoring": q("SELECT * FROM monitoring"),
           "run_log": q("SELECT * FROM run_log ORDER BY run_id"),
           "model_versions": q("SELECT * FROM model_versions"),
           "counts": {t: q(f"SELECT batch_id, COUNT(*) AS n FROM {t} GROUP BY batch_id")
                      for t in storage.BATCH_TABLES},
           "attention_batch_t4": q("SELECT COUNT(*) AS n, SUM(low_accuracy) AS low FROM predictions "
                                   "WHERE batch_id = 'batch_t4' AND fact_usd < 0.75 * pred_usd"),
           "current": registry.current_info()}
    for v in ("v2",):
        if (registry.MODELS / f"model_{v}.json").exists():
            res[f"card_{v}"] = registry.card(v)
    out = ROOT / "reports" / "system"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("записано", out / "summary.json")


if __name__ == "__main__":
    main()
