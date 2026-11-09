"""Эксперименты ПР3: базовые решения, линейные модели, PCR, kNN, дерево, SVR,
ансамбли, подбор гиперпараметров, выбор и сохранение итоговой модели.

Все сравнения идут по 5-блочной кросс-валидации на обучающей выборке,
тестовая (20 %) только откладывается для ПР4.
Запуск: python src/train.py  (или dvc repro train)
"""
import json
import locale
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import make_scorer, r2_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).parent))
from features import BASE_NUM, CAT, NEW_NUM, NUM, TARGET, CountryIndex, make_pipeline, md5  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "features" / "initial.parquet"
OUT = ROOT / "reports" / "experiments"
FIG = OUT / "figures"
MODELS = ROOT / "models"
P = yaml.safe_load((ROOT / "params.yaml").read_text())["train"]

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED = "#0b0b0b", "#52514e"
locale.setlocale(locale.LC_NUMERIC, "ru_RU.UTF-8")
plt.rcParams.update({"axes.formatter.use_locale": True, "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                     "grid.color": "#e3e2de", "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})


# ---------- метрики: модель предсказывает log10 дохода, ошибки считаются в USD
def mae_usd(y, p):
    return float(np.mean(np.abs(10 ** y - 10 ** p)))


def mape(y, p):
    return float(np.mean(np.abs(10 ** y - 10 ** p) / 10 ** y))


SCORING = {"mae": make_scorer(mae_usd, greater_is_better=False),
           "mape": make_scorer(mape, greater_is_better=False),
           "r2": make_scorer(r2_score)}


class CountryRule(BaseEstimator, RegressorMixin):
    """Базовое правило: прогноз = медиана дохода в стране по обучающим данным."""

    def fit(self, X, y):
        self.index_ = CountryIndex().fit(X[["country"]], y)
        return self

    def predict(self, X):
        return self.index_.transform(X[["country"]]).ravel()


def exp_group(x):
    bins = [0, 2, 5, 10, 15, 20, 30, 61]
    g = pd.cut(x["work_exp"], bins, right=False, labels=False)
    return g.fillna(-1).astype(int)


RESULTS = []
ESTIMATORS = {}


def run(name, family, est, X, y, cv, features="полный набор", params=None, log=True):
    """Кросс-валидация одного варианта + запись в таблицу и MLflow."""
    t0 = time.perf_counter()
    r = cross_validate(est, X, y, cv=cv, scoring=SCORING, return_train_score=True)
    row = {"name": name, "family": family, "features": features,
           "params": json.dumps(params or {}, ensure_ascii=False),
           "mae": -r["test_mae"].mean(), "mae_std": r["test_mae"].std(),
           "mape": -r["test_mape"].mean(), "r2": r["test_r2"].mean(), "r2_std": r["test_r2"].std(),
           "mae_train": -r["train_mae"].mean(), "fit_time": r["fit_time"].mean(),
           "folds_mae": json.dumps([round(-v, 1) for v in r["test_mae"]]),
           "date": date.today().isoformat()}
    if log:
        RESULTS.append(row)
        ESTIMATORS[name] = clone(est)
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"family": family, "features": features})
            mlflow.log_params({k: str(v) for k, v in (params or {}).items()})
            mlflow.log_metrics({k: float(row[k]) for k in
                                ["mae", "mae_std", "mape", "r2", "r2_std", "mae_train", "fit_time"]})
    print(f"{name:45s} MAE {row['mae']:8.0f} ± {row['mae_std']:5.0f}  R2 {row['r2']:.3f}  "
          f"{time.perf_counter() - t0:5.1f} c", flush=True)
    return row


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200, facecolor="white")
    plt.close(fig)


def feature_names(pipe):
    return [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    if mlflow.get_experiment_by_name("it_salary_pr3") is None:
        mlflow.create_experiment("it_salary_pr3", artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment("it_salary_pr3")

    data = pd.read_parquet(DATA)
    train, test = train_test_split(data, test_size=P["test_share"], random_state=P["seed"],
                                   stratify=exp_group(data))
    split = pd.concat([train[["response_id"]].assign(part="train"),
                       test[["response_id"]].assign(part="test")]).sort_values("response_id")
    split.to_csv(ROOT / "data" / "features" / "split.csv", index=False)
    X, y = train.drop(columns=TARGET).reset_index(drop=True), train[TARGET].to_numpy()
    cv = list(StratifiedKFold(P["n_folds"], shuffle=True, random_state=P["seed"])
              .split(X, exp_group(X)))
    summary = {"rows": len(data), "train": len(train), "test": len(test),
               "data_md5": md5(DATA)}
    print(summary)

    # ---------- базовые решения
    run("Медиана по всем", "базовое", DummyRegressor(strategy="median"), X, y, cv, "—")
    run("Правило: медиана страны", "базовое", CountryRule(), X, y, cv, "страна")

    # ---------- линейные модели и сила регуляризации
    path = []
    for a in np.logspace(-2, 4, 13):
        pipe = make_pipeline(Ridge(alpha=a))
        r = run(f"Ridge a={a:g}", "линейная", pipe, X, y, cv, log=False)
        nz = int((np.abs(pipe.fit(X, y).named_steps["model"].coef_) > 1e-12).sum())
        path.append({"model": "Ridge (L2)", "alpha": a, "mae": r["mae"], "nonzero": nz})
    for a in np.logspace(-4.5, -0.5, 9):
        pipe = make_pipeline(Lasso(alpha=a, max_iter=20000))
        r = run(f"Lasso a={a:g}", "линейная", pipe, X, y, cv, log=False)
        nz = int((pipe.fit(X, y).named_steps["model"].coef_ != 0).sum())
        path.append({"model": "Lasso (L1)", "alpha": a, "mae": r["mae"], "nonzero": nz})
    path = pd.DataFrame(path)
    path.to_csv(OUT / "regularization_path.csv", index=False)
    best_ridge = path[path.model == "Ridge (L2)"].sort_values("mae").iloc[0]["alpha"]
    lasso = path[path.model == "Lasso (L1)"]
    best_lasso = lasso.sort_values("mae").iloc[0]["alpha"]
    run(f"Ridge (L2), alpha = {best_ridge:.0f}", "линейная", make_pipeline(Ridge(alpha=best_ridge)),
        X, y, cv, params={"alpha": best_ridge})
    run(f"Lasso (L1), alpha = {best_lasso:g}", "линейная",
        make_pipeline(Lasso(alpha=best_lasso, max_iter=20000)), X, y, cv,
        params={"alpha": best_lasso})
    summary["path"] = path.to_dict("records")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    for (m, g), c in zip(path.groupby("model", sort=False), [BLUE, ORANGE]):
        ax[0].plot(g["alpha"], g["mae"] / 1000, marker="o", ms=4, lw=2, color=c, label=m)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("Сила регуляризации alpha (лог. шкала)")
    ax[0].set_ylabel("MAE на кросс-валидации, тыс. USD")
    ax[0].legend(frameon=False)
    ax[1].plot(lasso["alpha"], lasso["nonzero"], marker="o", ms=4, lw=2, color=ORANGE)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("alpha в Lasso (лог. шкала)")
    ax[1].set_ylabel("Число ненулевых коэффициентов")
    save(fig, "regularization.png")

    # коэффициенты Ridge на всей обучающей выборке
    ridge = make_pipeline(Ridge(alpha=best_ridge)).fit(X, y)
    coef = pd.Series(ridge.named_steps["model"].coef_, index=feature_names(ridge))
    coef_pct = (10 ** coef - 1) * 100
    summary["ridge_coef_log10"] = coef.round(4).to_dict()
    summary["ridge_coef_pct"] = coef_pct.round(1).to_dict()
    top = coef_pct.reindex(coef_pct.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top.index, top.values, color=[BLUE if v > 0 else ORANGE for v in top.values],
            height=0.7)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("Изменение прогноза дохода при росте признака на 1 ст. откл., %")
    save(fig, "ridge_coefficients.png")

    # ---------- PCR: PCA + линейная регрессия, выбор числа компонент
    n_feat = len(feature_names(ridge))
    pcr = []
    for k in range(1, n_feat + 1):
        r = run(f"PCR k={k}", "линейная на компонентах", make_pipeline(LinearRegression(), n_components=k),
                X, y, cv, log=False)
        pcr.append({"k": k, "mae": r["mae"], "mae_std": r["mae_std"], "r2": r["r2"]})
    pcr = pd.DataFrame(pcr)
    best = pcr["mae"].min()
    k_best = int(pcr[pcr["mae"] <= best * 1.01]["k"].min())  # наименьшее k в пределах 1 % от лучшего
    pca_fit = make_pipeline(LinearRegression(), n_components=n_feat).fit(X, y).named_steps["pca"]
    ratio = pca_fit.explained_variance_ratio_
    summary.update({"pcr": pcr.to_dict("records"), "pcr_k": k_best, "n_features": n_feat,
                    "pca_ratio": ratio.round(4).tolist(),
                    "pca_kaiser": int((pca_fit.explained_variance_ > 1).sum()),
                    "pca_k80": int(np.searchsorted(np.cumsum(ratio), 0.8) + 1)})
    run(f"PCR: PCA (k = {k_best}) + МНК", "линейная на компонентах",
        make_pipeline(LinearRegression(), n_components=k_best), X, y, cv, params={"k": k_best})

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].plot(pcr["k"], pcr["mae"] / 1000, marker="o", ms=4, lw=2, color=BLUE)
    ax[0].axvline(k_best, color=MUTED, lw=0.8, ls="--")
    ax[0].annotate(f"k = {k_best}", (k_best, pcr["mae"].max() / 1000), xytext=(5, -5),
                   textcoords="offset points", color=INK, va="top")
    ax[0].set_xlabel("Число главных компонент k")
    ax[0].set_ylabel("MAE на кросс-валидации, тыс. USD")
    ax[1].bar(range(1, n_feat + 1), np.cumsum(ratio) * 100, color=BLUE, width=0.7)
    ax[1].axhline(80, color=MUTED, lw=0.8, ls="--")
    ax[1].set_xlabel("Число главных компонент k")
    ax[1].set_ylabel("Накопленная доля дисперсии, %")
    save(fig, "pcr_components.png")

    # ---------- модели другой природы
    knn = []
    for k in [5, 10, 25, 50, 100]:
        r = run(f"kNN k={k}", "метрическая", make_pipeline(KNeighborsRegressor(n_neighbors=k)),
                X, y, cv, log=False)
        knn.append({"k": k, "mae": r["mae"]})
    k_knn = int(pd.DataFrame(knn).sort_values("mae").iloc[0]["k"])
    summary["knn"] = knn
    run(f"k ближайших соседей (k = {k_knn})", "метрическая",
        make_pipeline(KNeighborsRegressor(n_neighbors=k_knn)), X, y, cv, params={"k": k_knn})

    depth = []
    for d in list(range(1, 21)) + [None]:
        r = run(f"Дерево depth={d}", "дерево", make_pipeline(DecisionTreeRegressor(max_depth=d, random_state=0)),
                X, y, cv, log=False)
        depth.append({"depth": d, "mae": r["mae"], "mae_train": r["mae_train"]})
    depth = pd.DataFrame(depth)
    summary["tree"] = depth.to_dict("records")
    d_best = int(depth.dropna().sort_values("mae").iloc[0]["depth"])
    run(f"Дерево решений (глубина {d_best})", "дерево",
        make_pipeline(DecisionTreeRegressor(max_depth=d_best, random_state=0)), X, y, cv,
        params={"max_depth": d_best})
    run("Дерево решений без ограничения глубины", "дерево",
        make_pipeline(DecisionTreeRegressor(random_state=0)), X, y, cv, params={"max_depth": None})
    dd = depth.dropna()
    fig, ax = plt.subplots(figsize=(8, 3.9))
    ax.plot(dd["depth"], dd["mae_train"] / 1000, marker="o", ms=4, lw=2, color=BLUE,
            label="обучающие блоки")
    ax.plot(dd["depth"], dd["mae"] / 1000, marker="o", ms=4, lw=2, color=ORANGE,
            label="проверочные блоки")
    ax.set_xticks(range(1, 21))
    ax.set_xlabel("Максимальная глубина дерева")
    ax.set_ylabel("MAE, тыс. USD")
    ax.legend(frameon=False)
    save(fig, "tree_depth.png")

    run("Метод опорных векторов (RBF)", "ядровая", make_pipeline(SVR(C=1.0, epsilon=0.05)),
        X, y, cv, params={"C": 1.0, "epsilon": 0.05})

    # ---------- ансамбли
    run("Случайный лес (300 деревьев)", "ансамбль: бэггинг",
        make_pipeline(RandomForestRegressor(300, min_samples_leaf=5, n_jobs=-1, random_state=0)),
        X, y, cv, params={"n_estimators": 300, "min_samples_leaf": 5})
    run("Градиентный бустинг (по умолчанию)", "ансамбль: бустинг",
        make_pipeline(HistGradientBoostingRegressor(random_state=0)), X, y, cv)

    # ---------- польза новых признаков: убираем по одному
    variants = {"полный набор": {},
                "без country_index": {"country": False},
                "без exp_early, exp_late": {"num": [c for c in NUM if c not in ("exp_early", "exp_late")]},
                "без manager_senior": {"num": [c for c in NUM if c != "manager_senior"]},
                "без coding_before_work": {"num": [c for c in NUM if c != "coding_before_work"]},
                "без role_group": {"cat": []},
                "только признаки ПР1": {"num": BASE_NUM, "cat": [], "country": False}}
    abl = []
    for label, kw in variants.items():
        for mname, model in [("Ridge", Ridge(alpha=best_ridge)),
                             ("Бустинг", HistGradientBoostingRegressor(random_state=0))]:
            r = run(f"{mname}: {label}", "признаки", make_pipeline(model, **kw), X, y, cv, label, log=False)
            abl.append({"model": mname, "variant": label, "mae": r["mae"], "r2": r["r2"]})
    abl = pd.DataFrame(abl)
    abl.to_csv(OUT / "feature_ablation.csv", index=False)
    summary["ablation"] = abl.to_dict("records")
    # ---------- подбор гиперпараметров
    grid = {"model__learning_rate": [0.03, 0.05, 0.1], "model__max_depth": [3, 5, None],
            "model__max_iter": [200, 400], "model__min_samples_leaf": [20, 50]}
    gs = GridSearchCV(make_pipeline(HistGradientBoostingRegressor(random_state=0)), grid,
                      scoring=SCORING["mae"], cv=cv).fit(X, y)
    gres = pd.DataFrame(gs.cv_results_)
    gres["mae"] = -gres["mean_test_score"]
    gres[[c for c in gres if c.startswith("param_")] + ["mae", "std_test_score", "mean_fit_time"]] \
        .sort_values("mae").to_csv(OUT / "hgb_grid.csv", index=False)
    hgb_best = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
    summary["hgb_grid_size"] = len(gres)
    summary["hgb_best"] = hgb_best
    run("Градиентный бустинг (после подбора)", "ансамбль: бустинг",
        make_pipeline(HistGradientBoostingRegressor(random_state=0, **hgb_best)), X, y, cv,
        params=hgb_best)

    # ---------- сводная таблица и выбор итоговой модели
    res = pd.DataFrame(RESULTS)
    res.to_csv(OUT / "experiments.csv", index=False)
    cand = res[res.family != "базовое"].copy()
    best_mae = cand["mae"].min()
    rank = {"линейная на компонентах": 0, "линейная": 1, "дерево": 2, "метрическая": 3,
            "ядровая": 4, "ансамбль: бэггинг": 5, "ансамбль: бустинг": 5}
    close = cand[cand["mae"] <= best_mae * (1 + P["select_tolerance"])].copy()
    close["rank"] = close["family"].map(rank)
    chosen = close.sort_values(["rank", "mae"]).iloc[0]
    summary["best_mae"] = float(best_mae)
    summary["best_name"] = cand.sort_values("mae").iloc[0]["name"]
    summary["chosen"] = chosen["name"]
    summary["close"] = close["name"].tolist()
    print("лучшая:", summary["best_name"], "выбрана:", chosen["name"])

    order = res.sort_values("mae", ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = [MUTED if f == "базовое" else (ORANGE if n == chosen["name"] else BLUE)
              for f, n in zip(order["family"], order["name"])]
    ax.barh(order["name"], order["mae"] / 1000, xerr=order["mae_std"] / 1000, color=colors,
            height=0.65, error_kw={"ecolor": INK, "lw": 0.8, "capsize": 2})
    for yv, (v, e) in enumerate(zip(order["mae"] / 1000, order["mae_std"] / 1000)):
        ax.text(v + e + 0.5, yv, f"{v:.1f}".replace(".", ","), va="center", color=INK, fontsize=8)
    ax.set_xlabel("MAE на кросс-валидации, тыс. USD (среднее ± ст. откл.)")
    ax.set_xlim(0, order["mae"].max() / 1000 * 1.12)
    ax.grid(axis="y", visible=False)
    save(fig, "models_mae.png")

    # ---------- итоговая модель: обучение на всей обучающей выборке и сохранение
    params = json.loads(chosen["params"])
    final = clone(ESTIMATORS[chosen["name"]]).fit(X, y)
    joblib.dump(final, MODELS / "model_v1.joblib")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    card = {"version": "v1", "trained": date.today().isoformat(), "git_commit": commit,
            "data": "data/features/initial.parquet", "data_md5": summary["data_md5"],
            "train_rows": len(train), "split": "data/features/split.csv (train 80 %, test 20 %, seed 42)",
            "target": "log10(ConvertedCompYearly)", "algorithm": chosen["name"], "params": params,
            "features": feature_names(final), "cv_folds": P["n_folds"],
            "cv_mae_usd": round(float(chosen["mae"]), 1), "cv_mae_std": round(float(chosen["mae_std"]), 1),
            "cv_r2_log": round(float(chosen["r2"]), 4), "cv_mape": round(float(chosen["mape"]), 4),
            "sklearn": sklearn.__version__, "python": sys.version.split()[0]}
    (MODELS / "model_v1.json").write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
    with mlflow.start_run(run_name="итоговая модель v1"):
        mlflow.set_tags({"stage": "final", "family": chosen["family"]})
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({"cv_mae_usd": card["cv_mae_usd"], "cv_r2_log": card["cv_r2_log"]})
        mlflow.log_artifact(str(MODELS / "model_v1.json"))
    summary["card"] = card
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float),
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
