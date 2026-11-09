"""Пайплайн подготовки данных и признаков (ПР3).

prepare() одной командой превращает любой файл опроса (исходную часть или
порцию) в таблицу, которую принимает модель. Новые признаки и все шаги с
параметрами (медианы, индекс страны, масштаб, PCA) собраны в make_pipeline(),
поэтому при кросс-валидации они оцениваются заново на каждом обучающем блоке.

Запуск: python src/features.py  (обрабатывает initial.csv и все порции)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from check_quality import check  # noqa: E402
from eda import AGE, ORG, REMOTE, edu_level  # noqa: E402
from eda_initial import AGE_MAX, MIN_COUNTRY, SAL_MAX, SAL_MIN, role_group  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "features"

LANGS = {"lang_go": "Go", "lang_bash": "Bash/Shell (all shells)", "lang_php": "PHP"}

# признаки, которые были уже в ПР1 (базовый набор)
BASE_NUM = ["work_exp", "years_code", "age", "edu_level", "org_size_log", "remote",
            "manager", "n_languages", *LANGS]
# новые признаки по плану ПР2 (таблица 10); country_index считается в CountryIndex
NEW_NUM = ["exp_early", "exp_late", "manager_senior", "coding_before_work"]
NUM = BASE_NUM + NEW_NUM
CAT = ["role_group"]
TARGET = "log_salary"


def load(path):
    return pd.read_csv(path, low_memory=False)


def select(df):
    """Работающие профессиональные разработчики."""
    return df[(df["MainBranch"] == "I am a developer by profession")
              & (df["Employment"] == "Employed")]


def clean(df, with_target=True):
    """Очистка без параметров: правила DQ-3...DQ-6 из ПР2."""
    filled = df.drop(columns="ResponseId").notna().sum(axis=1)
    df = df[filled > 10].copy()
    for col in ["WorkExp", "YearsCode"]:
        df.loc[~df[col].between(0, 60), col] = np.nan
    df.loc[df["WorkExp"] > df["Age"].map(AGE_MAX) - 14, "WorkExp"] = np.nan
    if with_target:
        df = df[df["ConvertedCompYearly"].between(SAL_MIN, SAL_MAX)]
    return df


def to_table(df):
    """Исходные признаки в числовом виде; неизвестные ответы становятся пропуском."""
    x = pd.DataFrame(index=df.index)
    x["response_id"] = df["ResponseId"].astype(int)
    x["country"] = df["Country"]
    x["dev_type"] = df["DevType"]
    x["work_exp"] = df["WorkExp"]
    x["years_code"] = df["YearsCode"]
    x["age"] = df["Age"].map(AGE)                       # «Prefer not to say» -> NaN
    x["edu_level"] = df["EdLevel"].map(edu_level)       # «Other» -> NaN
    x["org_size_log"] = np.log10(df["OrgSize"].map(ORG))  # «I don't know» -> NaN
    x["remote"] = df["RemoteWork"].map(REMOTE)
    x["manager"] = (df["ICorPM"] == "People manager").astype(float)
    x.loc[df["ICorPM"].isna(), "manager"] = np.nan
    langs = df["LanguageHaveWorkedWith"].fillna("")
    items = langs.str.split(";")
    x["n_languages"] = items.str.len().where(langs != "")
    for name, lang in LANGS.items():
        x[name] = items.apply(lambda v, lang=lang: float(lang in v)).where(langs != "")
    if "ConvertedCompYearly" in df:
        x[TARGET] = np.log10(df["ConvertedCompYearly"])
    return x.reset_index(drop=True)


def prepare(path, with_target=True, seen_ids=frozenset()):
    """Файл опроса -> таблица для модели. Порция с ошибками DQ не обрабатывается."""
    raw = load(path)
    rep = check(raw, seen_ids)
    if rep["errors"]:
        raise ValueError(f"{Path(path).name}: порция отклонена: {rep['errors']}")
    table = to_table(clean(select(raw), with_target))
    return table, rep


def add_features(x):
    """Новые признаки без оцениваемых параметров (FunctionTransformer)."""
    x = x.copy()
    x["exp_early"] = x["work_exp"].clip(upper=10)
    x["exp_late"] = (x["work_exp"] - 10).clip(lower=0)
    x["manager_senior"] = ((x["manager"] == 1) & (x["work_exp"] >= 10)).astype(float)
    x.loc[x["manager"].isna() | x["work_exp"].isna(), "manager_senior"] = np.nan
    x["coding_before_work"] = (x["years_code"] - x["work_exp"]).clip(lower=0)
    x["role_group"] = x["dev_type"].map(role_group).fillna("Не указана")
    return x


class CountryIndex(BaseEstimator, TransformerMixin):
    """Медиана log10 дохода по стране, оценивается только на обучающих данных.

    Страны, где меньше min_count анкет, объединяются в «Другие»; страна,
    которой не было при обучении, получает значение «Других».
    """

    def __init__(self, min_count=MIN_COUNTRY):
        self.min_count = min_count

    def fit(self, X, y):
        s = pd.Series(np.asarray(y), index=X.index)
        country = X.iloc[:, 0]
        counts = country.value_counts()
        big = counts[counts >= self.min_count].index
        self.index_ = s.groupby(country[country.isin(big)]).median().to_dict()
        rest = s[~country.isin(big)]
        self.other_ = float(rest.median()) if len(rest) else float(s.median())
        return self

    def transform(self, X):
        v = X.iloc[:, 0].map(self.index_).astype(float).fillna(self.other_)
        return v.to_frame("country_index").to_numpy()

    def get_feature_names_out(self, input_features=None):
        return np.array(["country_index"])


def make_pipeline(model, num=NUM, cat=CAT, country=True, n_components=None):
    """Признаки -> предобработка -> (PCA) -> модель, один объект для fit/predict."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    parts = [("num", numeric, list(num))]
    if country:
        parts.append(("country", Pipeline([("index", CountryIndex()),
                                           ("scale", StandardScaler())]), ["country"]))
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                      list(cat)))
    steps = [("features", FunctionTransformer(add_features)),
             ("prep", ColumnTransformer(parts))]
    if n_components:
        steps.append(("pca", PCA(n_components=n_components, random_state=0)))
    steps.append(("model", model))
    return Pipeline(steps)


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = [ROOT / "data" / "initial" / "initial.csv"] + sorted(
        (ROOT / "data" / "incoming").glob("batch_*.csv"))
    seen, info = set(), {}
    for f in files:
        table, rep = prepare(f, seen_ids=frozenset(seen))
        seen |= set(load(f)["ResponseId"].dropna())
        out = OUT / (f.stem + ".parquet")
        table.to_parquet(out, index=False)
        info[out.name] = {"rows": int(len(table)), "md5": md5(out),
                          "dq_status": rep["status"], "warnings": rep["warnings"]}
        print(out.name, info[out.name]["rows"], info[out.name]["md5"])
    (OUT / "features_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1),
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
