"""Разбор результатов ПР3, на который ссылается отчет: нагрузки компонент,
признаки, которые оставляет Lasso, ошибка итоговой модели по диапазонам дохода,
сравнение с Ridge по блокам и сверка числа анкет с ПР2.

Запуск: python src/pr3_details.py  (стадия details в dvc.yaml)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).parent))
from eda_initial import SAL_MAX, SAL_MIN  # noqa: E402
from features import TARGET, load, make_pipeline, select  # noqa: E402
from train import exp_group  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "experiments"
P = yaml.safe_load((ROOT / "params.yaml").read_text())["train"]


def names(pipe):
    return [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]


def main():
    data = pd.read_parquet(ROOT / "data" / "features" / "initial.parquet")
    split = pd.read_csv(ROOT / "data" / "features" / "split.csv")
    train = data[data.response_id.isin(split[split.part == "train"].response_id)].reset_index(drop=True)
    X, y = train.drop(columns=TARGET), train[TARGET].to_numpy()
    cv = list(StratifiedKFold(P["n_folds"], shuffle=True, random_state=P["seed"]).split(X, exp_group(X)))
    res = {"train_exp_groups": exp_group(X).value_counts().sort_index().to_dict(),
           "train_median_salary": float(10 ** np.median(y))}

    # сверка с ПР2: сколько анкет с допустимым доходом отбросило правило DQ-3
    raw = select(load(ROOT / "data" / "initial" / "initial.csv"))
    ok = raw["ConvertedCompYearly"].between(SAL_MIN, SAL_MAX)
    empty = raw.drop(columns="ResponseId").notna().sum(axis=1) <= 10
    res["pr2_with_salary"] = int(ok.sum())
    res["dq3_dropped_with_salary"] = int((ok & empty).sum())

    # признаки, которые остаются в Lasso
    res["lasso"] = {}
    for a in [0.001, 0.00316, 0.0316, 0.1]:
        p = make_pipeline(Lasso(alpha=a, max_iter=20000)).fit(X, y)
        c = pd.Series(p.named_steps["model"].coef_, index=names(p))
        res["lasso"][str(a)] = {"nonzero": c[c != 0].round(4).to_dict(), "zero": c[c == 0].index.tolist()}

    # нагрузки компонент и их связь с доходом
    pcr = make_pipeline(LinearRegression(), n_components=25).fit(X, y)
    pca = pcr.named_steps["pca"]
    load_df = pd.DataFrame(pca.components_.T, index=names(pcr),
                           columns=[f"PC{i + 1}" for i in range(pca.n_components_)])
    z = pcr[:-1].transform(X)
    res["pc_corr_with_target"] = [round(float(np.corrcoef(z[:, i], y)[0, 1]), 3) for i in range(14)]
    res["pc_top_loadings"] = {pc: load_df[pc].abs().sort_values(ascending=False).head(5).round(3).to_dict()
                              for pc in ["PC1", "PC2", "PC3", "PC10"]}
    res["country_index_loadings"] = load_df.loc["country_index"].abs().sort_values(ascending=False) \
        .head(4).round(3).to_dict()
    res["cum_ratio"] = np.cumsum(pca.explained_variance_ratio_).round(4).tolist()

    # итоговая модель: относительная ошибка по диапазонам дохода (прогнозы кросс-валидации)
    card = json.loads((ROOT / "models" / "model_v1.json").read_text())
    final = make_pipeline(HistGradientBoostingRegressor(random_state=0, **card["params"]))
    pred = cross_val_predict(final, X, y, cv=cv)
    t, q = 10 ** y, 10 ** pred
    ape = np.abs(t - q) / t
    res["ape_mean"] = round(float(ape.mean()), 3)
    res["ape_median"] = round(float(np.median(ape)), 3)
    res["ape_by_income"] = {}
    for lo, hi in [(1e3, 1e4), (1e4, 3e4), (3e4, 1e5), (1e5, SAL_MAX + 1)]:
        m = (t >= lo) & (t < hi)
        res["ape_by_income"][f"{int(lo)}-{int(hi)}"] = {
            "n": int(m.sum()), "mape": round(float(ape[m].mean()), 3),
            "share_of_total": round(float(ape[m].sum() / ape.sum()), 3)}

    # бустинг против Ridge по блокам
    exp = pd.read_csv(OUT / "experiments.csv").set_index("name")
    hgb = json.loads(exp.loc[card["algorithm"], "folds_mae"])
    ridge = json.loads(exp.loc[[n for n in exp.index if n.startswith("Ridge")][0], "folds_mae"])
    res["hgb_vs_ridge_by_fold"] = [round(r - h, 1) for h, r in zip(hgb, ridge)]
    res["model_size_kb"] = round((ROOT / "models" / "model_v1.joblib").stat().st_size / 1024, 1)

    (OUT / "details.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
