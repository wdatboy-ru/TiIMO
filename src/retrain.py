"""Переобучение модели и правило замены (ПР5).

Претендент обучается на обучающей части исходных данных и на всех размеченных
анкетах принятых порций, кроме 30 % последней порции. На этих 30 % (и на тестовой
выборке ПР4) сравниваются претендент и действующая модель. Претендент заменяет
действующую модель, если его MAE не хуже более чем на 1 %, а медиана «факт / прогноз»
не дальше от единицы. В новых версиях нет признаков coding_before_work и
manager_senior (решение ПР4).
"""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).parent))
import registry  # noqa: E402
import storage  # noqa: E402
from features import NUM, TARGET, make_pipeline  # noqa: E402
from monitor import COLS  # noqa: E402
from evaluate import metrics  # noqa: E402
from interpret import fit_pcr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SY = yaml.safe_load((ROOT / "params.yaml").read_text())["system"]
NUM_NEW = [c for c in NUM if c not in SY["drop_features"]]


def holdout_mask(rec, batch_id, share):
    """Детерминированная доля анкет порции по хешу идентификатора."""
    h = (rec["response_id"].astype("int64") * 2654435761 % 2 ** 32) / 2 ** 32
    return (rec["batch_id"] == batch_id) & (h < share)


def run(con, trigger_batch, reason):
    cur_model, info = registry.load_current()
    cur_card = registry.card(info["version"])
    rec = storage.read(con, "SELECT * FROM records WHERE log_salary IS NOT NULL")
    hold = holdout_mask(rec, trigger_batch, SY["retrain"]["holdout_share"])
    train = rec[(rec["part"] == "train") | ((rec["part"] == "batch") & ~hold)]
    hold_df, test = rec[hold], rec[rec["part"] == "test"]
    new = make_pipeline(HistGradientBoostingRegressor(random_state=0, **cur_card["params"]), num=NUM_NEW)
    new.fit(train[COLS], train[TARGET].to_numpy())

    def score(model, df):
        return metrics(df[TARGET].to_numpy(), model.predict(df[COLS]))
    m_new, m_cur = score(new, hold_df), score(cur_model, hold_df)
    t_new, t_cur = score(new, test), score(cur_model, test)
    tol = SY["retrain"]["mae_tolerance"]
    replace = bool(m_new["mae"] <= m_cur["mae"] * (1 + tol)
                   and abs(np.log(m_new["bias"])) <= abs(np.log(m_cur["bias"])) + 1e-9)

    # «вилка» новой версии: остатки кросс-валидации на ее обучающих данных
    cvp = cross_val_predict(new, train[COLS], train[TARGET].to_numpy(), cv=KFold(5, shuffle=True, random_state=0))
    lo, hi = np.quantile(train[TARGET].to_numpy() - cvp, [0.1, 0.9])
    versions = sorted(int(p.stem.split("_v")[1]) for p in registry.MODELS.glob("model_v*.json"))
    version = f"v{versions[-1] + 1}"
    batches = sorted(set(train.loc[train["part"] == "batch", "batch_id"]))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    card = {"version": version, "trained": datetime.now().isoformat(timespec="seconds"), "git_commit": commit,
            "reason": reason, "parent": info["version"], "algorithm": cur_card["algorithm"],
            "params": cur_card["params"], "features": NUM_NEW + ["country_index", "role_group (one-hot)"],
            "data": {"initial_train_rows": int((train["part"] == "train").sum()), "batches": batches,
                     "batch_rows": int((train["part"] == "batch").sum()),
                     "holdout": f"{SY['retrain']['holdout_share']:.0%} порции {trigger_batch} ({len(hold_df)} анкет)"},
            "train_rows": int(len(train)), "band": [round(10 ** lo, 3), round(10 ** hi, 3)],
            "holdout_new": m_new, "holdout_cur": m_cur, "test_new": t_new, "test_cur": t_cur,
            "decision": "заменяет действующую" if replace else "не заменяет"}
    joblib.dump(new, registry.MODELS / f"model_{version}.joblib")
    joblib.dump(fit_pcr(train, NUM_NEW, COLS), registry.MODELS / f"pcr_{version}.joblib")
    (registry.MODELS / f"model_{version}.json").write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
    con.execute("INSERT OR REPLACE INTO model_versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (version, card["trained"], card["train_rows"], json.dumps(card["data"], ensure_ascii=False),
                 card["data"]["holdout"], m_new["mae"], m_cur["mae"], m_new["bias"], m_cur["bias"],
                 t_new["mae"], t_cur["mae"], card["decision"]))
    con.commit()
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("it_salary_system")
    with mlflow.start_run(run_name=f"модель {version}"):
        mlflow.set_tags({"parent": info["version"], "decision": card["decision"], "reason": reason})
        mlflow.log_params({"train_rows": card["train_rows"], "batches": ",".join(batches), **cur_card["params"]})
        mlflow.log_metrics({"holdout_mae_new": m_new["mae"], "holdout_mae_cur": m_cur["mae"],
                            "test_mae_new": t_new["mae"], "test_mae_cur": t_cur["mae"]})
        mlflow.log_artifact(str(registry.MODELS / f"model_{version}.json"))
    if replace:
        registry.set_current(version, reason)
    return card
