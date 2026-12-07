"""Проверки качества порции (требования DQ-1...DQ-9 из ПР2) отдельными функциями.

Каждая функция возвращает (число нарушений, блокирующая ли проверка, пояснение).
Блокирующее нарушение означает, что порция в систему не принимается.
run_checks() собирает все проверки в один отчет, его использует ПР4 (evaluate.py)
и сценарий обработки порции в ПР5.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from check_quality import EDU_PREFIX, KEY, KNOWN, MIN_FILLED, MIN_WITH_SALARY, REQUIRED  # noqa: E402
from eda_initial import AGE_MAX, SAL_MAX, SAL_MIN  # noqa: E402


def professionals(df):
    return df[(df["MainBranch"] == "I am a developer by profession") & (df["Employment"] == "Employed")]


def with_salary(df):
    pro = professionals(df)
    return pro[pro["ConvertedCompYearly"].between(SAL_MIN, SAL_MAX)]


def q1_schema(df):
    miss = [c for c in REQUIRED if c not in df.columns]
    return len(miss), True, f"нет столбцов: {miss}" if miss else ""


def q2_ids(df, seen_ids=frozenset()):
    ids = df["ResponseId"]
    empty, dup, seen = int(ids.isna().sum()), int(ids.duplicated().sum()), int(ids.isin(seen_ids).sum())
    n = empty + dup + seen
    return n, True, f"пустых {empty}, повторов {dup}, уже загружены {seen}" if n else ""


def q3_empty_forms(df):
    filled = df.drop(columns="ResponseId").notna().sum(axis=1)
    n = int((filled <= MIN_FILLED).sum())
    return n, False, f"анкет с {MIN_FILLED} и менее полями: {n} (исключаются)" if n else ""


def q4_salary_range(df):
    s = professionals(df)["ConvertedCompYearly"]
    n = int((s.notna() & ~s.between(SAL_MIN, SAL_MAX)).sum())
    return n, False, f"доход вне [{SAL_MIN}; {SAL_MAX}]: {n} (исключаются)" if n else ""


def q5_experience(df):
    pro = professionals(df)
    out = (~pro["WorkExp"].between(0, 60) & pro["WorkExp"].notna()) \
        | (~pro["YearsCode"].between(0, 60) & pro["YearsCode"].notna())
    older = pro["WorkExp"] > pro["Age"].map(AGE_MAX) - 14
    n = int((out | older).sum())
    return n, False, f"стаж вне [0; 60] или больше возраста: {n} (заменяется пропуском)" if n else ""


def q6_categories(df, limit=0.05):
    pro = professionals(df)
    shares = {}
    for col, values in KNOWN.items():
        v = pro[col].dropna()
        shares[col] = float((~v.isin(values)).mean()) if len(v) else 0.0
    v = pro["EdLevel"].dropna()
    shares["EdLevel"] = float((~v.str.startswith(EDU_PREFIX)).mean()) if len(v) else 0.0
    bad = {k: round(s, 3) for k, s in shares.items() if s > limit}
    return len(bad), True, f"доля неизвестных категорий больше {limit:.0%}: {bad}" if bad else ""


def q7_missing_key(df, warn=0.05, stop=0.20):
    miss = with_salary(df)[KEY].isna().mean()
    worst = float(miss.max()) if len(miss) else 0.0
    if worst > stop:
        return 1, True, f"пропусков в ключевых признаках больше {stop:.0%}: {miss[miss > stop].round(3).to_dict()}"
    if worst > warn:
        return 1, False, f"пропусков в ключевых признаках больше {warn:.0%}: {miss[miss > warn].round(3).to_dict()}"
    return 0, False, ""


def q8_volume(df):
    n = len(with_salary(df))
    return int(n < MIN_WITH_SALARY), False, \
        f"анкет с доходом {n} < {MIN_WITH_SALARY}, показатели неточные" if n < MIN_WITH_SALARY else ""


CHECKS = {
    "Q1 схема (16 столбцов)": q1_schema,
    "Q2 ResponseId не пуст, уникален, не загружался": q2_ids,
    "Q3 анкеты с > 10 заполненными полями": q3_empty_forms,
    "Q4 доход 1 000–1 000 000 USD": q4_salary_range,
    "Q5 стаж 0–60 лет и не больше возраста − 14": q5_experience,
    "Q6 неизвестных категорий не более 5 %": q6_categories,
    "Q7 пропусков ключевых признаков не более 5 % / 20 %": q7_missing_key,
    "Q8 анкет с доходом не менее 1 000": q8_volume,
}


def run_checks(df, seen_ids=frozenset()):
    """Все проверки порции. ok=False, если сработала хотя бы одна блокирующая."""
    rep = {"rows": int(len(df)), "checks": {}}
    for name, fn in CHECKS.items():
        n, blocking, note = fn(df, seen_ids) if fn is q2_ids else fn(df)
        rep["checks"][name] = {"violations": int(n), "blocking": blocking, "note": note}
        if name.startswith("Q1") and n:
            break  # без нужных столбцов остальные проверки не имеют смысла
    rep["ok"] = not any(c["violations"] and c["blocking"] for c in rep["checks"].values())
    return rep
