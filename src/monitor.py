"""Ключевые показатели, качество модели и правила мониторинга для одной порции (ПР5).

Пороги модели и данных взяты из ПР4 (params.yaml: evaluate.batches), остальные из
раздела system.monitor. Каждое правило дает строку: уровень, показатель, значение,
порог, статус («норма», «предупреждение», «переобучение») и реакцию.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import metrics, psi  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text())
EV, SY = PARAMS["evaluate"], PARAMS["system"]
COLS = ["response_id", "country", "dev_type", "work_exp", "years_code", "age", "edu_level",
        "org_size_log", "remote", "manager", "n_languages", "lang_go", "lang_bash", "lang_php"]
PSI_NAMES = {"country": "страны", "work_exp": "опыта", "years_code": "стажа программирования",
             "org_size_log": "размера компании", "remote": "формата работы", "age": "возраста"}


def pca_reference(model, train_X, k=SY["kpi_k"]):
    """PCA на признаках обучающей выборки в том виде, в каком их видит модель."""
    pca = PCA(n_components=k, random_state=0).fit(model[:-1].transform(train_X[COLS]))
    return pca, float(pca.explained_variance_ratio_.sum())


def var_share(model, pca, X):
    """Какую долю разброса признаков порции объясняют k компонент обучающей выборки."""
    Z = model[:-1].transform(X[COLS]) - pca.mean_
    return float((Z @ pca.components_.T).var(axis=0).sum() / Z.var(axis=0).sum())


def component_scores(model, pca, X):
    """Значения главных компонент для анкет (те же scaler и PCA, что в показателе)."""
    return (model[:-1].transform(X[COLS]) - pca.mean_) @ pca.components_.T


def loadings(model, pca, top=3):
    """Наибольшие по модулю нагрузки каждой компоненты."""
    names = [n.split("__", 1)[1] for n in model.named_steps["prep"].get_feature_names_out()]
    out = []
    for i, comp in enumerate(pca.components_):
        idx = np.argsort(-np.abs(comp))[:top]
        out.append({"pc": f"PC{i + 1}", "var": float(pca.explained_variance_ratio_[i]),
                    "top": ", ".join(f"{names[j]} {comp[j]:+.2f}".replace(".", ",") for j in idx)})
    return out


def train_records():
    """Обучающая часть исходных данных (из файлов проекта, хранилище не нужно)."""
    data = pd.read_parquet(ROOT / "data" / "features" / "initial.parquet")
    part = data["response_id"].map(pd.read_csv(ROOT / "data" / "features" / "split.csv")
                                   .set_index("response_id")["part"])
    return data[part == "train"]


def batch_kpis(model, X, y_log, pred_log, pca):
    has = ~np.isnan(y_log)
    usd, q = 10 ** y_log[has], 10 ** pred_log[has]
    at10 = (10 ** model.predict(X[COLS].assign(work_exp=10.0))).mean()
    at2 = (10 ** model.predict(X[COLS].assign(work_exp=2.0))).mean()
    return {"n_with_salary": int(has.sum()), "median_usd": float(np.median(usd)),
            "under_share": float(np.mean(usd < 0.75 * q)), "exp_premium": float(at10 / at2),
            "pca_var_k": var_share(model, pca, X)}


def model_quality(y_log, pred_log, band):
    has = ~np.isnan(y_log)
    m = metrics(y_log[has], pred_log[has])
    err = y_log[has] - pred_log[has]
    m["in_band"] = float(np.mean((err >= np.log10(band[0])) & (err <= np.log10(band[1]))))
    return m


def batch_psi(train_X, X):
    return {f: psi(train_X[f], X[f]) for f in EV["psi_features"]}


def rules(m, k, prev_k, psis, dq, duration, ref_var, test_mae):
    rows = []
    lim, mon = EV["batches"], SY["monitor"]

    def add(level, metric, value, thr, bad, status, reaction):
        rows.append({"level": level, "metric": metric, "value": float(value), "threshold": thr,
                     "status": status if bad else "норма", "reaction": reaction if bad else ""})

    if prev_k:
        ch = k["median_usd"] / prev_k["median_usd"] - 1
        add("предметная область", "изменение медианного дохода", ch, "±10 %", abs(ch) > mon["kpi_change_warn"],
            "предупреждение", "проверить состав порции и курс пересчета валют")
    add("предметная область", f"доля дисперсии {SY['kpi_k']} компонент", k["pca_var_k"],
        f"не ниже {ref_var - mon['var_drop_max']:.3f}".replace(".", ","),
        k["pca_var_k"] < ref_var - mon["var_drop_max"], "переобучение", "пересчитать PCA и переобучить модель")
    add("данные", "анкет с доходом", k["n_with_salary"], "не меньше 1 000", k["n_with_salary"] < 1000,
        "предупреждение", "показатели порции считать неточными")
    q7 = dq["checks"].get("Q7 пропусков ключевых признаков не более 5 % / 20 %", {})
    add("данные", "пропуски ключевых признаков", q7.get("violations", 0), "не больше 5 %",
        bool(q7.get("violations")), "предупреждение", "проверить анкету и выгрузку")
    for f, v in psis.items():
        if f == "country":
            status = "переобучение" if v > lim["psi_retrain"] else "предупреждение"
            add("данные", "PSI страны", v, "0,10 / 0,25", v > lim["psi_warn"], status,
                "проверить состав стран; выше 0,25 переобучить модель")
        else:
            add("данные", f"PSI {PSI_NAMES[f]}", v, "0,25", v > lim["psi_retrain"], "переобучение",
                "переобучить модель")
    add("модель", "MAE, USD", m["mae"], f"не больше {test_mae * (1 + lim['mae_growth_max']):.0f}",
        m["mae"] > test_mae * (1 + lim["mae_growth_max"]), "переобучение", "переобучить модель")
    add("модель", "факт / прогноз, медиана", m["bias"], "0,90–1,10",
        not lim["bias_range"][0] <= m["bias"] <= lim["bias_range"][1], "переобучение", "переобучить модель")
    add("модель", "MedAPE", m["medape"], "не больше 0,30", m["medape"] > mon["medape_warn"],
        "предупреждение", "разобрать ошибки по срезам")
    add("техническое", "время обработки, с", duration, "не больше 60", duration > mon["duration_max_s"],
        "предупреждение", "проверить ресурсы и объем порции")
    return pd.DataFrame(rows)
