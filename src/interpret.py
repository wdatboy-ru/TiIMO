"""Линейная модель на главных компонентах (PCR) для объяснения прогноза (требование C-02).

Прогноз дохода и «вилку» дает итоговая модель (градиентный бустинг, выбран в ПР3),
а объяснение строится по линейной модели StandardScaler -> PCA (14 компонент) ->
LinearRegression, обученной на тех же данных. Вклад компоненты в прогноз — это
коэффициент, умноженный на значение компоненты (на шкале log10 дохода); в процентах
дохода это 10 ** вклад - 1.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).parent))
from features import TARGET, make_pipeline  # noqa: E402

K = 14   # число компонент PCR из ПР3 (выбрано кросс-валидацией)


def fit_pcr(train, num, cols):
    pcr = make_pipeline(LinearRegression(), num=num, n_components=K)
    return pcr.fit(train[cols], train[TARGET].to_numpy())


def names(pcr):
    return [n.split("__", 1)[1] for n in pcr.named_steps["prep"].get_feature_names_out()]


def describe(pcr, top=3):
    """Для каждой компоненты: доля дисперсии, главные нагрузки и эффект +1 ст. откл. на доход."""
    pca, lr = pcr.named_steps["pca"], pcr.named_steps["model"]
    feat = names(pcr)
    out = []
    for i, comp in enumerate(pca.components_):
        idx = np.argsort(-np.abs(comp))[:top]
        sd = float(np.sqrt(pca.explained_variance_[i]))
        out.append({"pc": f"PC{i + 1}", "var": float(pca.explained_variance_ratio_[i]),
                    "effect_1sd": float(10 ** (lr.coef_[i] * sd) - 1),
                    "top": ", ".join(f"{feat[j]} {comp[j]:+.2f}" for j in idx)})
    return out


def explain(pcr, X, top=3):
    """Три компоненты с наибольшим по модулю вкладом в прогноз каждой анкеты."""
    z = pcr[:-1].transform(X)
    contrib = z * pcr.named_steps["model"].coef_
    desc = describe(pcr)
    res = []
    for row, c in zip(z, contrib):
        idx = np.argsort(-np.abs(c))[:top]
        res.append([{"pc": desc[j]["pc"], "share_pct": round(float(10 ** c[j] - 1) * 100, 1),
                     "top": desc[j]["top"]} for j in idx])
    return 10 ** pcr.predict(X), res
