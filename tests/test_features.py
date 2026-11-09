import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import CountryIndex, add_features, make_pipeline, prepare  # noqa: E402

BATCH = ROOT / "data" / "incoming" / "batch_01.csv"


def test_new_features():
    x = pd.DataFrame({"work_exp": [3.0, 15.0, np.nan], "years_code": [8.0, 12.0, 5.0],
                      "manager": [1.0, 1.0, 0.0], "dev_type": ["Data scientist", None, "x"]})
    f = add_features(x)
    assert f["exp_early"].tolist()[:2] == [3.0, 10.0]
    assert f["exp_late"].tolist()[:2] == [0.0, 5.0]
    assert f["manager_senior"].tolist()[:2] == [0.0, 1.0]
    assert np.isnan(f["manager_senior"].iloc[2])
    assert f["coding_before_work"].tolist()[:2] == [5.0, 0.0]
    assert f["role_group"].tolist() == ["Данные и ИИ", "Не указана", "Другое"]


def test_country_index_uses_only_fit_data():
    x = pd.DataFrame({"country": ["A"] * 40 + ["B"] * 5})
    y = np.r_[np.full(40, 5.0), np.full(5, 4.0)]
    ci = CountryIndex(min_count=30).fit(x, y)
    out = ci.transform(pd.DataFrame({"country": ["A", "B", "новая"]})).ravel()
    assert out.tolist() == [5.0, 4.0, 4.0]   # B и неизвестная страна -> «Другие»


def test_prepare_is_repeatable():
    a, _ = prepare(BATCH)
    b, _ = prepare(BATCH)
    pd.testing.assert_frame_equal(a, b)
    assert a["log_salary"].between(3, 6).all()
    assert a["response_id"].is_unique


def test_rejects_broken_batch(tmp_path):
    df = pd.read_csv(BATCH, low_memory=False).drop(columns="Age")
    bad = tmp_path / "bad.csv"
    df.to_csv(bad, index=False)
    with pytest.raises(ValueError):
        prepare(bad)


def test_pipeline_predicts_on_new_batch():
    train, _ = prepare(ROOT / "data" / "incoming" / "batch_02.csv")
    new, _ = prepare(BATCH)
    pipe = make_pipeline(Ridge()).fit(train.drop(columns="log_salary"), train["log_salary"])
    pred = pipe.predict(new.drop(columns="log_salary"))
    assert len(pred) == len(new) and np.isfinite(pred).all()
