"""ПР4: оценка итоговой модели v1 на отложенной выборке и на порциях.

Пороги приемки записаны в params.yaml (раздел evaluate) отдельным коммитом
до первого запуска этого скрипта. Здесь: метрики на тесте с бутстреп-интервалами,
сравнение с базовыми решениями, «вилка» прогноза, срезы, перестановочная
важность, частичная зависимость, локальные объяснения, связь с главными
компонентами, устойчивость, проверки качества данных, порции и PSI, паспорт.

Запуск: python src/evaluate.py  (стадия evaluate в dvc.yaml)
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).parent))
from eda_initial import MIN_COUNTRY  # noqa: E402
from features import TARGET, add_features, load, prepare  # noqa: E402
from features import make_pipeline as pipe  # noqa: E402
from quality import run_checks  # noqa: E402
from train import AQUA, BLUE, INK, MUTED, ORANGE, CountryRule, exp_group  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "evaluation"
FIG = OUT / "figures"
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text())
P, PT = PARAMS["evaluate"], PARAMS["train"]
plt.rcParams["axes.axisbelow"] = True  # сетка под столбцами
RAW = ["country", "work_exp", "years_code", "age", "edu_level", "org_size_log", "remote",
       "manager", "n_languages", "lang_go", "lang_bash", "lang_php", "dev_type"]
NAMES = {"country": "страна", "work_exp": "опыт работы", "years_code": "стаж программирования",
         "age": "возраст", "edu_level": "образование", "org_size_log": "размер компании",
         "remote": "формат работы", "manager": "руководитель", "n_languages": "число языков",
         "lang_go": "язык Go", "lang_bash": "Bash/Shell", "lang_php": "язык PHP", "dev_type": "роль"}


def metrics(y, p):
    t, q = 10 ** y, 10 ** p
    ape = np.abs(t - q) / t
    return {"n": int(len(y)), "mae": float(np.mean(np.abs(t - q))), "medape": float(np.median(ape)),
            "mape": float(ape.mean()), "r2_log": float(r2_score(y, p)) if len(y) > 1 else float("nan"),
            "bias": float(np.median(t / q)), "under_share": float(np.mean(t < 0.75 * q))}


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def psi(ref, cur, bins=10):
    """Индекс стабильности распределения; пропуск считается отдельным интервалом."""
    ref, cur = pd.Series(ref).reset_index(drop=True), pd.Series(cur).reset_index(drop=True)
    if ref.dtype == object or ref.nunique() <= 12:
        if ref.dtype == object:
            share = ref.value_counts(normalize=True)
            keep = share[share >= 0.01].index
            ref, cur = ref.where(ref.isin(keep) | ref.isna(), "другие"), cur.where(cur.isin(keep) | cur.isna(), "другие")
        r = ref.fillna("пропуск").astype(str).value_counts(normalize=True)
        c = cur.fillna("пропуск").astype(str).value_counts(normalize=True)
    else:
        edges = np.unique(np.nanquantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        r = pd.cut(ref, edges).value_counts(normalize=True, dropna=False)
        c = pd.cut(cur, edges).value_counts(normalize=True, dropna=False)
    idx = r.index.union(c.index)
    r, c = r.reindex(idx, fill_value=0).clip(lower=1e-4), c.reindex(idx, fill_value=0).clip(lower=1e-4)
    return float(((c - r) * np.log(c / r)).sum())


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200, facecolor="white")
    plt.close(fig)


def country_groups(train):
    usd = 10 ** train[TARGET]
    cnt = train["country"].value_counts()
    med = usd.groupby(train["country"]).median()

    def group(c):
        if c == "United States of America":
            return "США"
        if cnt.get(c, 0) < MIN_COUNTRY:
            return "малые страны (< 30 анкет)"
        m = med[c]
        return "высокий доход (≥ 60 тыс.)" if m >= 60000 else (
            "средний доход (25–60 тыс.)" if m >= 25000 else "низкий доход (< 25 тыс.)")
    return group


def slice_table(test, p, band):
    lo, hi = np.log10(band)
    rows = []
    err = test[TARGET].to_numpy() - p
    for title, key in test.attrs["slices"].items():
        for val, idx in test.groupby(key, observed=True).groups.items():
            i = test.index.get_indexer(idx)
            m = metrics(test[TARGET].to_numpy()[i], p[i])
            m["in_band"] = float(np.mean((err[i] >= lo) & (err[i] <= hi)))
            rows.append({"slice": title, "group": str(val), **m})
    return pd.DataFrame(rows)


def explain(model, row, typical):
    """Вклад признака: насколько изменится прогноз, если заменить значение на типичное."""
    base = model.predict(row)[0]
    out = {}
    for col in RAW:
        r = row.copy()
        r[col] = typical[col]
        out[col] = float(10 ** (base - model.predict(r)[0]) - 1)
    return 10 ** base, out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "demo").mkdir(exist_ok=True)
    rng = np.random.default_rng(P["seed"])
    res = {}

    data = pd.read_parquet(ROOT / "data" / "features" / "initial.parquet")
    part = data["response_id"].map(pd.read_csv(ROOT / "data" / "features" / "split.csv")
                                   .set_index("response_id")["part"])
    train, test = data[part == "train"].reset_index(drop=True), data[part == "test"].reset_index(drop=True)
    Xtr, ytr = train.drop(columns=TARGET), train[TARGET].to_numpy()
    Xte, yte = test.drop(columns=TARGET), test[TARGET].to_numpy()
    card = json.loads((ROOT / "models" / "model_v1.json").read_text())
    model = joblib.load(ROOT / "models" / "model_v1.joblib")
    best = card["algorithm"]
    res["sizes"] = {"train": len(train), "test": len(test)}

    # ---------- 1. тестовая выборка: итоговая модель и сравнение
    preds = {best: model.predict(Xte)}
    others = {"Медиана по всем": DummyRegressor(strategy="median"),
              "Правило: медиана страны": CountryRule(),
              "Ridge (L2), alpha = 316": pipe(Ridge(alpha=316.22776601683796)),
              "Случайный лес (300 деревьев)": pipe(RandomForestRegressor(
                  300, min_samples_leaf=5, n_jobs=1, random_state=0))}
    for name, est in others.items():
        preds[name] = est.fit(Xtr, ytr).predict(Xte)
    idx = rng.integers(0, len(yte), size=(P["n_boot"], len(yte)))
    usd = 10 ** yte
    abs_err = {n: np.abs(usd - 10 ** p) for n, p in preds.items()}
    table = []
    for name, p in preds.items():
        m = metrics(yte, p)
        yb, pb = yte[idx], p[idx]
        r2b = 1 - ((yb - pb) ** 2).sum(1) / ((yb - yb.mean(1, keepdims=True)) ** 2).sum(1)
        ape = abs_err[name] / usd
        m.update({"model": name, "mae_ci": ci(abs_err[name][idx].mean(1)), "r2_ci": ci(r2b),
                  "medape_ci": ci(np.median(ape[idx], axis=1))})
        table.append(m)
    res["test"] = table
    pd.DataFrame(table).to_csv(OUT / "test_models.csv", index=False)
    rule = "Правило: медиана страны"
    res["diff"] = {}
    for other in [rule, "Ridge (L2), alpha = 316", "Случайный лес (300 деревьев)"]:
        d = (abs_err[best] - abs_err[other])[idx].mean(1)
        res["diff"][other] = {"mean": float((abs_err[best] - abs_err[other]).mean()), "ci": ci(d),
                              "significant": bool(ci(d)[1] < 0 or ci(d)[0] > 0)}
    gain = 1 - abs_err[best][idx].mean(1) / abs_err[rule][idx].mean(1)
    res["gain_vs_rule"] = {"value": float(1 - abs_err[best].mean() / abs_err[rule].mean()), "ci": ci(gain)}
    res["cv"] = {"mae": card["cv_mae_usd"], "mae_std": card["cv_mae_std"], "r2_log": card["cv_r2_log"]}

    # «вилка» прогноза: квантили остатков на кросс-валидации обучающей выборки (тест не используется)
    cv = list(StratifiedKFold(PT["n_folds"], shuffle=True, random_state=PT["seed"]).split(Xtr, exp_group(Xtr)))
    cvp = cross_val_predict(clone(model), Xtr, ytr, cv=cv)
    lo, hi = np.quantile(ytr - cvp, P["band"])
    band = (10 ** lo, 10 ** hi)
    p = preds[best]
    err = yte - p
    res["band"] = {"factors": [round(band[0], 3), round(band[1], 3)],
                   "coverage_test": float(np.mean((err >= lo) & (err <= hi))),
                   "cv_medape": float(np.median(np.abs(10 ** ytr - 10 ** cvp) / 10 ** ytr))}
    acc = P["accept"]
    tm = next(t for t in table if t["model"] == best)
    res["accept"] = {
        "mae": {"value": tm["mae"], "limit": acc["mae_max"], "ok": tm["mae"] <= acc["mae_max"]},
        "gain_vs_rule": {"value": res["gain_vs_rule"]["value"], "limit": acc["gain_vs_rule_min"],
                         "ok": res["gain_vs_rule"]["value"] >= acc["gain_vs_rule_min"]},
        "r2_log": {"value": tm["r2_log"], "limit": acc["r2_log_min"], "ok": tm["r2_log"] >= acc["r2_log_min"]},
        "medape": {"value": tm["medape"], "limit": acc["medape_max"], "ok": tm["medape"] <= acc["medape_max"]}}

    # ---------- 2. диагностика: прогноз против факта и остатки
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(10 ** p / 1000, usd / 1000, s=7, alpha=0.35, color=BLUE, linewidths=0, label="анкеты тестовой выборки")
    g = np.array([1, 1000])
    ax.plot(g, g, color=INK, lw=1.2, label="прогноз = факт")
    ax.plot(g, g * band[0], color=ORANGE, lw=1, ls="--", label=f"«вилка» 80 %: ×{band[0]:.2f} … ×{band[1]:.2f}".replace(".", ","))
    ax.plot(g, g * band[1], color=ORANGE, lw=1, ls="--")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlim(8, 400), ax.set_ylim(1, 1000)
    ax.set_xlabel("Прогноз модели, тыс. USD в год (логарифмическая шкала)")
    ax.set_ylabel("Фактический доход, тыс. USD в год (логарифмическая шкала)")
    ax.legend(loc="upper left", frameon=False)
    save(fig, "pred_vs_fact.png")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    a1.hist(err, bins=60, color=BLUE, edgecolor="white", linewidth=0.4)
    for v in (lo, hi):
        a1.axvline(v, color=ORANGE, ls="--", lw=1)
    a1.set_xlabel("Остаток: log10(факт) − log10(прогноз)")
    a1.set_ylabel("Число анкет")
    q = pd.qcut(p, 10, labels=False)
    grp = pd.DataFrame({"q": q, "p": 10 ** p / 1000, "e": err}).groupby("q")
    a2.plot(grp["p"].median(), grp["e"].median(), marker="o", color=BLUE, lw=2, ms=6, label="медиана остатка")
    a2.fill_between(grp["p"].median(), grp["e"].quantile(0.1), grp["e"].quantile(0.9), color=BLUE, alpha=0.15,
                    label="10–90-й процентили")
    a2.axhline(0, color=INK, lw=0.8)
    a2.set_xlabel("Прогноз, тыс. USD (децили прогноза)")
    a2.set_ylabel("Остаток, log10")
    a2.legend(frameon=False, loc="lower right")
    save(fig, "residuals.png")
    res["residuals"] = {"median": float(np.median(err)), "skew": float(pd.Series(err).skew()),
                        "share_over_2x": float(np.mean(err > np.log10(2))),
                        "share_under_half": float(np.mean(err < -np.log10(2))),
                        "decile_median": grp["e"].median().round(3).tolist(),
                        "decile_pred": grp["p"].median().round(1).tolist()}

    # ---------- 3. срезы
    group = country_groups(train)
    test["country_group"] = test["country"].map(group)
    test["exp_group"] = pd.cut(test["work_exp"], [0, 2, 5, 10, 20, 61], right=False,
                               labels=["0–1", "2–4", "5–9", "10–19", "20 и больше"])
    test["income"] = pd.cut(usd, [0, 1e4, 3e4, 1e5, 1e7], right=False,
                            labels=["< 10 тыс.", "10–30 тыс.", "30–100 тыс.", "≥ 100 тыс."])
    test["role"] = add_features(test)["role_group"]
    test.attrs["slices"] = {"страна": "country_group", "опыт, лет": "exp_group",
                            "фактический доход, USD": "income", "роль": "role"}
    slices = slice_table(test, p, band)
    slices.to_csv(OUT / "slices.csv", index=False)
    res["slices"] = slices.round(4).to_dict("records")

    # справочные числа для текста: медианы стран, разброс внутри стран, кто дает доход < 10 тыс.
    usd_tr = 10 ** train[TARGET]
    med = usd_tr.groupby(train["country"]).median()
    res["country_median_train"] = {c: float(med[c]) for c in
                                   ["United States of America", "India", "Germany", "Ukraine", "Poland", "Brazil"]}
    big = train["country"].value_counts()
    big = big[big >= MIN_COUNTRY].index
    sd = train[train["country"].isin(big)].groupby("country")[TARGET].std()
    res["within_country_std_log"] = sd.groupby(sd.index.map(group)).mean().round(3).to_dict()
    res["low_income_test_by_group"] = test.loc[usd < 1e4, "country_group"].value_counts().to_dict()
    ind = train[(train["country"] == "India") & (train["work_exp"] <= 2)]
    res["india_junior_median"] = {"n": int(len(ind)), "median": float(10 ** ind[TARGET].median())}
    share = train["country"].value_counts(normalize=True)
    res["psi_country_categories"] = int((share >= 0.01).sum()) + 1

    # ---------- 4. перестановочная важность (рост MAE, USD) на тесте
    base = tm["mae"]
    imp = []
    for col in RAW:
        inc = []
        for _ in range(10):
            Xp = Xte.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            inc.append(np.mean(np.abs(usd - 10 ** model.predict(Xp))) - base)
        imp.append({"feature": col, "name": NAMES[col], "mae_increase": float(np.mean(inc)), "std": float(np.std(inc))})
    imp = pd.DataFrame(imp).sort_values("mae_increase", ascending=False)
    imp.to_csv(OUT / "importance.csv", index=False)
    res["importance"] = imp.round(1).to_dict("records")
    # коррелированные признаки опыта вместе (одна перестановка строк на все три столбца)
    trio = ["work_exp", "years_code", "age"]
    inc = []
    for _ in range(10):
        Xp = Xte.copy()
        perm = rng.permutation(len(Xp))
        Xp[trio] = Xp[trio].to_numpy()[perm]
        inc.append(np.mean(np.abs(usd - 10 ** model.predict(Xp))) - base)
    res["importance_trio"] = {"mae_increase": float(np.mean(inc)), "std": float(np.std(inc)),
                              "sum_single": float(imp.set_index("feature").loc[trio, "mae_increase"].sum())}
    # на уровне признаков модели (нужно для производных признаков)
    Xt, est = model[:-1].transform(Xte), model[-1]
    names = card["features"]
    lvl = {}
    for j, n in enumerate(names):
        inc = []
        for _ in range(10):
            Z = Xt.copy()
            Z[:, j] = rng.permutation(Z[:, j])
            inc.append(np.mean(np.abs(usd - 10 ** est.predict(Z))) - base)
        lvl[n] = round(float(np.mean(inc)), 1)
    res["importance_model_level"] = dict(sorted(lvl.items(), key=lambda kv: -kv[1]))

    fig, ax = plt.subplots(figsize=(8, 5))
    o = imp.iloc[::-1]
    ax.barh(o["name"], o["mae_increase"] / 1000, xerr=o["std"] / 1000, color=BLUE, height=0.6,
            error_kw={"ecolor": INK, "lw": 0.8, "capsize": 2})
    for yv, (v, e) in enumerate(zip(o["mae_increase"] / 1000, o["std"] / 1000)):
        ax.text(max(v, 0) + e + 0.3, yv, f"{v:.1f}".replace(".", ","), va="center", fontsize=8, color=INK)
    ax.set_xlabel("Рост MAE при перемешивании признака, тыс. USD")
    ax.grid(axis="y", visible=False)
    save(fig, "importance.png")

    # ---------- 5. частичная зависимость (среднее геометрическое прогноза)
    num_top = [c for c in imp["feature"] if c not in ("country", "dev_type")][:2]
    pdp = {}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    top_c = train["country"].value_counts().head(10).index
    vals = [10 ** model.predict(Xte.assign(country=c)).mean() / 1000 for c in top_c]
    short = {"United States of America": "США", "Germany": "Германия", "India": "Индия",
             "United Kingdom of Great Britain and Northern Ireland": "Великобритания", "Canada": "Канада",
             "France": "Франция", "Ukraine": "Украина", "Brazil": "Бразилия", "Italy": "Италия",
             "Netherlands": "Нидерланды", "Spain": "Испания", "Poland": "Польша", "Australia": "Австралия"}
    order = np.argsort(vals)
    axes[0].barh([short.get(top_c[i], top_c[i]) for i in order], [vals[i] for i in order], color=BLUE, height=0.6)
    axes[0].set_xlabel("Средний прогноз, тыс. USD")
    axes[0].set_title("Страна (10 самых частых)", fontsize=10)
    axes[0].grid(axis="y", visible=False)
    pdp["country"] = {short.get(c, c): round(v, 1) for c, v in zip(top_c, vals)}
    for ax, col in zip(axes[1:], num_top):
        u = np.sort(Xtr[col].dropna().unique())
        grid = u if len(u) <= 12 else np.unique(np.round(np.nanquantile(Xtr[col], np.linspace(0.01, 0.99, 25)), 1))
        if col == "work_exp":
            grid = np.arange(0, 41, 2)
        v = [10 ** model.predict(Xte.assign(**{col: g})).mean() / 1000 for g in grid]
        pdp[col] = {"grid": [float(g) for g in grid], "pred": [round(float(x), 1) for x in v]}
        ax.plot(grid, v, color=BLUE, lw=2, marker="o", ms=4)
        ax.set_title(NAMES[col].capitalize(), fontsize=10)
        ax.set_ylabel("Средний прогноз, тыс. USD")
        ax.set_xlabel({"work_exp": "лет", "years_code": "лет", "org_size_log": "log10 числа сотрудников",
                       "age": "лет (середина группы)", "remote": "0 — офис … 3 — удаленно",
                       "edu_level": "уровень (0–7)", "n_languages": "число языков"}.get(col, ""))
    save(fig, "pdp.png")
    res["pdp"] = pdp

    # ---------- 6. локальные объяснения
    typical = {c: (Xtr[c].mode().iloc[0] if Xtr[c].dtype == object else float(Xtr[c].median())) for c in RAW}
    usable = (usd >= 1e4) & test["country"].map(train["country"].value_counts()).fillna(0).ge(100).to_numpy()
    cases = {}
    ok = np.where(usable & (np.abs(err) < np.log10(1.05)))[0]
    cases["верный прогноз"] = ok[np.argsort(np.abs(test["work_exp"].to_numpy()[ok] - np.nanmedian(test["work_exp"])))[0]]
    for title, qv, sign in [("переоценка (факт ниже прогноза)", 0.05, -1), ("недооценка (факт выше прогноза)", 0.95, 1)]:
        cand = np.where(usable & (np.sign(err) == sign))[0]
        target = np.quantile(err[usable], qv)
        cases[title] = cand[np.argmin(np.abs(err[cand] - target))]
    local = []
    for title, i in cases.items():
        row = Xte.iloc[[i]]
        pred_usd, contrib = explain(model, row, typical)
        top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:3]
        local.append({"case": title, "country": row["country"].iloc[0], "work_exp": row["work_exp"].iloc[0],
                      "age": row["age"].iloc[0], "org_size_log": row["org_size_log"].iloc[0],
                      "remote": row["remote"].iloc[0], "manager": row["manager"].iloc[0],
                      "role": add_features(row)["role_group"].iloc[0], "fact": float(usd[i]),
                      "pred": float(pred_usd), "top": [(NAMES[k], round(v, 3)) for k, v in top]})
    res["local"] = local
    res["typical"] = {k: (v if isinstance(v, str) else round(v, 3)) for k, v in typical.items()}

    # ---------- 7. связь прогноза с главными компонентами признаков
    pca = PCA(n_components=14, random_state=0).fit(model[:-1].transform(Xtr))
    Zte = pca.transform(Xt)
    link = []
    for k in range(14):
        load_ = pd.Series(pca.components_[k], index=names).abs().sort_values(ascending=False).head(3)
        link.append({"pc": f"PC{k + 1}", "var_ratio": round(float(pca.explained_variance_ratio_[k]), 3),
                     "corr_pred": round(float(np.corrcoef(Zte[:, k], p)[0, 1]), 3),
                     "corr_fact": round(float(np.corrcoef(Zte[:, k], yte)[0, 1]), 3),
                     "corr_resid": round(float(np.corrcoef(Zte[:, k], err)[0, 1]), 3),
                     "top": ", ".join(load_.index)})
    res["pca_link"] = link
    lr = LinearRegression().fit(Zte, p)
    res["pca_r2_of_pred"] = round(float(lr.score(Zte, p)), 3)

    # ---------- 8. устойчивость к шуму и пропускам
    def noisy(X, scale):
        X = X.copy()
        for c in ["work_exp", "years_code"]:
            X[c] = (X[c] * rng.normal(1, scale, len(X))).round().clip(0, 60)
        return X

    def holes(X, col, share=0.2):
        X = X.copy()
        m = rng.random(len(X)) < share
        X.loc[m, col] = "Неизвестная страна" if col == "country" else np.nan
        return X
    scen = {"без возмущений": Xte, "шум 10 % в опыте и стаже": noisy(Xte, 0.1),
            "шум 20 % в опыте и стаже": noisy(Xte, 0.2), "20 % пропусков в опыте": holes(Xte, "work_exp"),
            "20 % пропусков в размере компании": holes(Xte, "org_size_log"),
            "20 % неизвестных стран": holes(Xte, "country"),
            "все возмущения вместе": holes(holes(noisy(Xte, 0.1), "work_exp"), "country")}
    res["robustness"] = [{"scenario": k, **{m: metrics(yte, model.predict(X))[m] for m in ["mae", "medape", "r2_log"]}}
                         for k, X in scen.items()]

    # ---------- 9. проверки качества данных: испорченный файл и реальные порции
    raw_init = load(ROOT / "data" / "initial" / "initial.csv")
    seen = set(raw_init["ResponseId"].dropna())
    batch_raw = {f.stem: load(f) for f in sorted((ROOT / "data" / "incoming").glob("batch_*.csv"))}
    dq = {}
    for name, df in batch_raw.items():
        rep = run_checks(df, frozenset(seen))
        seen |= set(df["ResponseId"].dropna())
        dq[name] = rep
    res["dq_batches"] = dq
    b4 = batch_raw["batch_04"]
    pro = b4[(b4["MainBranch"] == "I am a developer by profession") & (b4["Employment"] == "Employed")
             & b4["ConvertedCompYearly"].between(1e4, 1e6)]
    bad = pro.sample(300, random_state=P["seed"]).reset_index(drop=True)
    seen3 = set(raw_init["ResponseId"]) | set().union(*(set(batch_raw[f"batch_0{i}"]["ResponseId"]) for i in (1, 2, 3)))
    bad.loc[[0, 1], "ResponseId"] = bad.loc[2, "ResponseId"]              # 2 повтора
    bad.loc[3:5, "ResponseId"] = batch_raw["batch_03"]["ResponseId"].iloc[:3].to_numpy()  # 3 уже загружены
    bad.loc[6:10, "WorkExp"] = -3                                          # 5 отрицательный стаж
    bad.loc[11:14, ["Age", "WorkExp"]] = ["18-24 years old", 30]           # 4 стаж больше возраста
    bad.loc[15:17, "ConvertedCompYearly"] = 500                            # 3 доход вне диапазона
    bad.loc[20:44, "RemoteWork"] = "Fully remote, 4-day week"              # 25 неизвестная категория
    bad.loc[50:89, "OrgSize"] = np.nan                                     # 40 пропусков ключевого признака
    bad.to_csv(ROOT / "data" / "demo" / "corrupted_batch.csv", index=False)
    res["dq_corrupted"] = run_checks(bad, frozenset(seen3))
    res["dq_no_column"] = run_checks(bad.drop(columns="Country"), frozenset(seen3))["checks"]

    # ---------- 10. модель на порциях и PSI
    rows = []
    feats = {f"batch_0{i}": pd.read_parquet(ROOT / "data" / "features" / f"batch_0{i}.parquet") for i in range(1, 5)}
    pool = pd.concat(feats.values(), ignore_index=True)
    low = pool["country"].map(group).eq("низкий доход (< 25 тыс.)").to_numpy()
    w = np.where(low, 10.0, 1.0)
    # порции в порядке поступления анкет (по номеру ResponseId, стадия time_batches)
    for k in range(1, 5):
        feats[f"batch_t{k}"] = prepare(ROOT / "data" / "incoming_time" / f"batch_t{k}.csv")[0]
    res["id_trend"] = json.loads((ROOT / "reports" / "time" / "id_trend.json").read_text())
    feats["сценарий А: сдвиг состава стран"] = pool.sample(1600, weights=w, random_state=P["seed"])
    b = pool.sample(1600, random_state=P["seed"] + 1).copy()
    b[TARGET] = b[TARGET] + np.log10(1.15)
    feats["сценарий Б: доход вырос на 15 %"] = b
    for name, df in feats.items():
        X, y = df.drop(columns=TARGET), df[TARGET].to_numpy()
        pb = model.predict(X)
        r = {"batch": name, "scenario": not name.startswith("batch"), **metrics(y, pb),
             "in_band": float(np.mean(((y - pb) >= lo) & ((y - pb) <= hi)))}
        for f in P["psi_features"]:
            r[f"psi_{f}"] = psi(Xtr[f], X[f])
        r["psi_target"] = psi(pd.Series(ytr), pd.Series(y))
        rows.append(r)
    bt = pd.DataFrame(rows)
    bt.to_csv(OUT / "batches.csv", index=False)
    res["batches"] = bt.round(4).to_dict("records")
    lim = P["batches"]
    res["batch_alerts"] = {}
    for r in rows:
        a = []
        if r["mae"] > tm["mae"] * (1 + lim["mae_growth_max"]):
            a.append("рост MAE")
        if not lim["bias_range"][0] <= r["bias"] <= lim["bias_range"][1]:
            a.append("смещение прогноза")
        for f in P["psi_features"]:
            if r[f"psi_{f}"] > lim["psi_retrain"]:
                a.append(f"PSI {f} > {lim['psi_retrain']}")
            elif r[f"psi_{f}"] > lim["psi_warn"]:
                a.append(f"PSI {f} > {lim['psi_warn']}")
        res["batch_alerts"][r["batch"]] = a

    labels = ["1", "2", "3", "4", "t1", "t2", "t3", "t4", "А", "Б"]
    nb = len(labels)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    colors = [BLUE] * 4 + [AQUA] * 4 + [MUTED] * 2
    a1.bar(labels, bt["mae"] / 1000, color=colors, width=0.6)
    a1.axhspan(tm["mae_ci"][0] / 1000, tm["mae_ci"][1] / 1000, color=MUTED, alpha=0.12, label="95 %-ный интервал MAE на тесте")
    a1.axhline(tm["mae"] * (1 + lim["mae_growth_max"]) / 1000, color=ORANGE, ls="--", lw=1.2, label="порог: тест + 10 %")
    a1.set_ylabel("MAE, тыс. USD")
    a1.set_xlabel("Порция: 1–4 случайные, t1–t4 по порядку поступления, А и Б — сценарии")
    a1.legend(frameon=False, loc="lower left", fontsize=8)
    a1.grid(axis="x", visible=False)
    feats_show = ["country", "work_exp", "org_size_log", "remote"]
    wd = 0.2
    pal = [BLUE, ORANGE, AQUA, MUTED]
    for k, f in enumerate(feats_show):
        a2.bar(np.arange(nb) + (k - 1.5) * wd, bt[f"psi_{f}"], width=wd, color=pal[k], label=NAMES[f])
    a2.axhline(lim["psi_warn"], color=INK, ls=":", lw=1)
    a2.axhline(lim["psi_retrain"], color=INK, ls="--", lw=1)
    a2.text(nb - 0.55, lim["psi_retrain"] + 0.01, "0,25", fontsize=8, ha="right")
    a2.text(nb - 0.55, lim["psi_warn"] + 0.01, "0,10", fontsize=8, ha="right")
    a2.set_xticks(np.arange(nb), labels)
    a2.set_ylabel("PSI относительно обучающей выборки")
    a2.set_xlabel("Порция")
    a2.legend(frameon=False, fontsize=8, loc="center left")
    a2.grid(axis="x", visible=False)
    save(fig, "batches.png")

    # ---------- 11. паспорт модели и решение
    # срез по фактическому доходу в ограничения не идет: при таком срезе смещение к среднему неизбежно
    feat_sl = slices[slices["slice"] != "фактический доход, USD"]
    worst = feat_sl[(feat_sl["n"] >= 30) & ((feat_sl["medape"] > acc["medape_max"] * 1.5)
                                            | ~feat_sl["bias"].between(*lim["bias_range"]))]
    real = [r for r in rows if not r["scenario"]]
    batches_ok = all(not res["batch_alerts"][r["batch"]] for r in real)
    accepted = all(v["ok"] for v in res["accept"].values())
    decision = ("используется с ограничениями" if accepted and batches_ok and len(worst)
                else "используется" if accepted and batches_ok else "возвращается на доработку")
    res["passport"] = {
        "назначение": "оценка рыночного годового дохода ИТ-специалиста по профилю и «вилка» 80 % для HR-аналитика",
        "алгоритм": f"{best}, {card['params']}, версия {card['version']}, models/model_v1.joblib",
        "данные обучения": f"исходная часть SO Survey 2025, {card['train_rows']} анкет (80 %), md5 {card['data_md5']}",
        "качество": f"MAE на тесте {tm['mae']:.0f} USD {tm['mae_ci']}, R2(log) {tm['r2_log']:.3f}, "
                    f"медианная отн. ошибка {tm['medape']:.3f}",
        "важнейшие признаки": [r["name"] for r in res["importance"][:5]],
        "ограничения": [f"{r['slice']}: {r['group']} (n={r['n']}, медианная ошибка {r['medape']:.2f}, "
                        f"факт/прогноз {r['bias']:.2f})" for r in worst.to_dict("records")]
                      + ["доход ниже 10 тыс. USD: медианная ошибка "
                         f"{slices.loc[slices['group'] == '< 10 тыс.', 'medape'].iloc[0]:.2f}, прогноз завышен"],
        "решение": decision}
    (OUT / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"accept": res["accept"], "decision": decision, "alerts": res["batch_alerts"]},
                     ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
