"""Сценарий обработки новой порции одной командой (ПР5).

    python src/process_batch.py init                          # хранилище + исходная часть + модель v1
    python src/process_batch.py data/incoming/batch_01.csv    # загрузка -> проверки -> признаки ->
                                                              # прогноз -> показатели -> журнал
    python src/process_batch.py ФАЙЛ --no-retrain             # без автоматического переобучения

Повторная обработка той же порции перезаписывает ее строки (идемпотентность).
Порция с блокирующим нарушением проверок качества не обрабатывается, причина
пишется в журнал run_log.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import registry  # noqa: E402
import retrain  # noqa: E402
import storage  # noqa: E402
from eda_initial import SAL_MAX, SAL_MIN  # noqa: E402
from features import NUM, TARGET, clean, load, md5, select, to_table  # noqa: E402
from interpret import fit_pcr  # noqa: E402
import joblib  # noqa: E402
from monitor import COLS, SY, batch_kpis, batch_psi, component_scores, model_quality, pca_reference, rules  # noqa: E402
from evaluate import metrics as metrics_log  # noqa: E402
from quality import run_checks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now().isoformat(timespec="seconds")


def log_run(con, started, batch_id, file, status, rows, duration, version, message):
    con.execute("INSERT INTO run_log (started_at, batch_id, file, status, rows, duration_s, model_version, message) "
                "VALUES (?,?,?,?,?,?,?,?)", (started, batch_id, str(file), status, rows, round(duration, 3), version, message))
    con.commit()


def init(con):
    data = pd.read_parquet(ROOT / "data" / "features" / "initial.parquet")
    part = data["response_id"].map(pd.read_csv(ROOT / "data" / "features" / "split.csv")
                                   .set_index("response_id")["part"])
    rec = data.assign(batch_id="initial", part=part)
    storage.write_batch(con, "records", rec[["batch_id", "part"] + COLS + [TARGET]])
    raw_init = pd.read_csv(ROOT / "data" / "initial" / "initial.csv", usecols=["ResponseId"])
    storage.write_batch(con, "raw_ids", pd.DataFrame({"batch_id": "initial",
                                                      "response_id": raw_init["ResponseId"].astype(int)}))
    con.execute("INSERT OR REPLACE INTO batches VALUES (?,?,?,?,?,?,?,?,?)",
                ("initial", "data/initial/initial.csv", md5(ROOT / "data" / "features" / "initial.parquet"), now(),
                 None, len(rec), len(rec), "исходная часть (обучение и тест)", "v1"))
    ev = json.loads((ROOT / "reports" / "evaluation" / "metrics.json").read_text())
    card = registry.card("v1")
    con.execute("INSERT OR REPLACE INTO model_versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                ("v1", card["trained"], card["train_rows"], "исходная часть, обучающие 80 %", "тест ПР4",
                 None, None, None, None, ev["accept"]["mae"]["value"], None, "исходная модель (ПР3, ПР4)"))
    con.commit()
    if not (registry.MODELS / "pcr_v1.joblib").exists():
        joblib.dump(fit_pcr(rec[rec["part"] == "train"], NUM, COLS), registry.MODELS / "pcr_v1.joblib")
    if not registry.CURRENT.exists():
        registry.set_current("v1", "исходная модель ПР3, принята в ПР4")
    print("хранилище готово:", storage.db_path(), "| анкет исходной части:", len(rec))


def table_from_raw(raw):
    t = to_table(clean(select(raw), with_target=False))
    ok = t[TARGET].between(np.log10(SAL_MIN), np.log10(SAL_MAX))
    t.loc[~ok, TARGET] = np.nan          # доход вне диапазона: прогноз есть, факта для метрик нет
    return t


def process(con, file, allow_retrain=True):
    t0, started = time.perf_counter(), now()
    file = Path(file)
    batch_id = file.stem
    raw = load(file)
    # все идентификаторы уже принятых порций и исходной части (DQ-2), а не только отобранные анкеты
    seen = storage.read(con, "SELECT response_id FROM raw_ids WHERE batch_id != ?", (batch_id,))["response_id"]
    dq = run_checks(raw, frozenset(seen))
    model, info = registry.load_current()
    if not dq["ok"]:
        msg = "; ".join(f"{k.split()[0]}: {v['note']}" for k, v in dq["checks"].items()
                        if v["violations"] and v["blocking"])
        con.execute("INSERT OR REPLACE INTO batches VALUES (?,?,?,?,?,?,?,?,?)",
                    (batch_id, str(file), md5(file), started, len(raw), None, None, "отклонена", info["version"]))
        log_run(con, started, batch_id, file, "отклонена", len(raw), time.perf_counter() - t0, info["version"], msg)
        return {"batch": batch_id, "status": "отклонена", "message": msg}

    storage.write_batch(con, "raw_ids", pd.DataFrame({"batch_id": batch_id,
                                                      "response_id": raw["ResponseId"].astype(int)}))
    t = table_from_raw(raw)
    X, y = t[COLS], t[TARGET].to_numpy()
    pred = model.predict(X)
    lo, hi = info["band"]
    known = set(model["prep"].named_transformers_["country"].named_steps["index"].index_)
    fact = 10 ** t[TARGET]
    low_acc = (~X["country"].isin(known)) | (fact < 1e4)
    storage.write_batch(con, "records", t.assign(batch_id=batch_id, part="batch")[["batch_id", "part"] + COLS + [TARGET]])
    train_X = storage.read(con, "SELECT * FROM records WHERE part = 'train'")
    pca, ref_var = pca_reference(model, train_X)
    pcr = registry.load_pcr(info["version"])
    pcr_log = pcr.predict(X)
    z = component_scores(model, pca, X)
    storage.write_batch(con, "predictions", pd.DataFrame({
        "batch_id": batch_id, "response_id": X["response_id"], "model_version": info["version"],
        "pred_usd": 10 ** pred, "low_usd": 10 ** pred * lo, "high_usd": 10 ** pred * hi,
        "fact_usd": fact, "low_accuracy": low_acc.astype(int), "pcr_usd": 10 ** pcr_log,
        **{f"pc{i + 1}": z[:, i] for i in range(z.shape[1])}}))
    has = ~np.isnan(y)
    m = model_quality(y, pred, info["band"])
    k = batch_kpis(model, X, y, pred, pca)
    psis = batch_psi(train_X, X[has])
    prev = storage.read(con, "SELECT batch_id FROM batches WHERE status = 'принята' AND batch_id != ? "
                             "ORDER BY loaded_at DESC LIMIT 1", (batch_id,))
    prev_k = None
    if len(prev):
        pk = storage.read(con, "SELECT kpi, value FROM kpi_history WHERE batch_id = ?", (prev["batch_id"][0],))
        prev_k = dict(zip(pk["kpi"], pk["value"]))
    mon = rules(m, k, prev_k, psis, dq, time.perf_counter() - t0, ref_var, info["test_mae"])

    k["pcr_mae"] = metrics_log(y[has], pcr_log[has])["mae"]
    kpi = {**k, **{f"model_{n}": v for n, v in m.items() if n != "n"},
           **{f"psi_{f}": v for f, v in psis.items()}, "pca_var_ref": ref_var}
    storage.write_batch(con, "kpi_history", pd.DataFrame(
        {"batch_id": batch_id, "kpi": list(kpi), "value": list(kpi.values()), "model_version": info["version"]}))
    lab = t[has]
    ck = (10 ** lab[TARGET]).groupby(lab["country"]).agg(["size", "median"]).reset_index()
    ck.columns = ["country", "n", "median_usd"]
    storage.write_batch(con, "country_kpi", ck.assign(batch_id=batch_id))
    storage.write_batch(con, "monitoring", mon.assign(batch_id=batch_id))
    pro = select(raw)
    con.execute("INSERT OR REPLACE INTO batches VALUES (?,?,?,?,?,?,?,?,?)",
                (batch_id, str(file), md5(file), started, len(raw), len(pro), int(has.sum()), "принята", info["version"]))
    alerts = mon[mon["status"] != "норма"]
    duration = time.perf_counter() - t0
    log_run(con, started, batch_id, file, "принята", len(t), duration, info["version"],
            "; ".join(f"{r.metric}: {r.status}" for r in alerts.itertuples()) or "нарушений нет")
    out = {"batch": batch_id, "status": "принята", "rows": len(t), "with_salary": int(has.sum()),
           "duration_s": round(duration, 2), "model": info["version"], "alerts": len(alerts)}

    # переобучение: по сигналу мониторинга или после накопления новых размеченных анкет
    # анкеты, на которых уже учились действующая модель и последний претендент (даже отклоненный),
    # повторно не считаются: иначе после отказа переобучение запускалось бы на каждой порции
    def used(version):
        data = registry.card(version).get("data")
        return set(data.get("batches", [])) if isinstance(data, dict) else set()
    last = storage.read(con, "SELECT version FROM model_versions ORDER BY trained_at DESC LIMIT 1")["version"]
    trained_on = used(info["version"]) | (used(last[0]) if len(last) else set())
    new_rows = storage.read(con, "SELECT batch_id, COUNT(*) AS n FROM records WHERE part = 'batch' "
                                 "AND log_salary IS NOT NULL GROUP BY batch_id")
    new_rows = int(new_rows.loc[~new_rows["batch_id"].isin(trained_on), "n"].sum())
    signals = list(mon.loc[mon["status"] == "переобучение", "metric"])
    reason = (f"сигнал мониторинга: {', '.join(signals)}" if signals else
              f"плановое: {new_rows} новых размеченных анкет" if new_rows >= SY["retrain"]["new_rows_min"] else "")
    if allow_retrain and reason:
        card = retrain.run(con, batch_id, reason)
        out["retrain"] = {"version": card["version"], "decision": card["decision"], "reason": reason}
        log_run(con, now(), batch_id, file, "переобучение", card["train_rows"], 0.0, card["version"],
                f"{reason}; претендент {card['version']} {card['decision']}")
    return out


def main():
    ap = argparse.ArgumentParser(description="обработка порции анкет")
    ap.add_argument("file", help="CSV-файл порции или init")
    ap.add_argument("--no-retrain", action="store_true")
    a = ap.parse_args()
    con = storage.connect()
    if a.file == "init":
        init(con)
        return
    res = process(con, a.file, allow_retrain=not a.no_retrain)
    print(json.dumps(res, ensure_ascii=False))
    sys.exit(2 if res["status"] == "отклонена" else 0)


if __name__ == "__main__":
    main()
