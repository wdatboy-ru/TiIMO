import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluate import psi  # noqa: E402
from quality import run_checks  # noqa: E402

BATCH = ROOT / "data" / "incoming" / "batch_01.csv"


def sample():
    df = pd.read_csv(BATCH, low_memory=False)
    return df[(df["MainBranch"] == "I am a developer by profession")
              & (df["Employment"] == "Employed")].head(200).reset_index(drop=True)


def test_clean_sample_passes():
    rep = run_checks(sample())
    assert rep["ok"]
    assert rep["checks"]["Q8 анкет с доходом не менее 1 000"]["violations"] == 1  # мало анкет: только предупреждение


def test_broken_sample_rejected():
    df = sample()
    df.loc[1, "ResponseId"] = df.loc[0, "ResponseId"]
    df.loc[2:4, "WorkExp"] = -1
    df.loc[5:30, "RemoteWork"] = "что-то новое"
    rep = run_checks(df)
    c = rep["checks"]
    assert not rep["ok"]
    assert c["Q2 ResponseId не пуст, уникален, не загружался"]["violations"] == 1
    assert c["Q5 стаж 0–60 лет и не больше возраста − 14"]["violations"] == 3
    assert c["Q6 неизвестных категорий не более 5 %"]["blocking"]


def test_seen_ids_and_schema():
    df = sample()
    assert not run_checks(df, frozenset(df["ResponseId"].head(3)))["ok"]
    rep = run_checks(df.drop(columns="Country"))
    assert not rep["ok"] and len(rep["checks"]) == 1


def test_psi():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert psi(a, pd.Series(rng.normal(0, 1, 5000))) < 0.02
    assert psi(a, pd.Series(rng.normal(1, 1, 5000))) > 0.25
    c = pd.Series(["A"] * 80 + ["B"] * 20)
    assert psi(c, pd.Series(["A"] * 20 + ["B"] * 80)) > 0.25
