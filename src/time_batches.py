"""Порции в порядке поступления анкет.

Дат заполнения в выгрузке Stack Overflow нет: опубликован только ResponseId. Номер
сквозной (1…49 191), и состав анкет по нему меняется систематически (доля США в первых
10 % номеров 23,9 %, в последних 10,9 %), чего при случайной нумерации не было бы.
Поэтому номер берется как приближение порядка поступления. Опрос шел 29.05–23.06.2025.

Анкеты четырех порций из ПР2 (data/incoming) объединяются, сортируются по ResponseId и
делятся на четыре равные части: data/incoming_time/batch_t1…t4.csv. Обучающие данные
(data/initial) не меняются, поэтому результаты ПР2–ПР3 остаются прежними.

Запуск: python src/time_batches.py  (стадия time_batches в dvc.yaml)
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "incoming"
OUT = ROOT / "data" / "incoming_time"
N = 4


def id_trend(raw_path, parts=10):
    """Доля США и медиана дохода по десятым долям номеров во всем опросе."""
    d = pd.read_csv(raw_path, usecols=["ResponseId", "Country", "ConvertedCompYearly"], low_memory=False)
    dec = pd.qcut(d["ResponseId"], parts, labels=False)
    return {"us_share": d.groupby(dec)["Country"].apply(lambda c: round(float((c == "United States of America").mean()), 3)).tolist(),
            "median_income": d.groupby(dec)["ConvertedCompYearly"].median().round(0).tolist(),
            "ids": [int(d["ResponseId"].min()), int(d["ResponseId"].max())], "rows": int(len(d)),
            "ids_consecutive": bool((np.diff(np.sort(d["ResponseId"])) == 1).all())}


def make_corrupted(folder, seed=42):
    """Испорченный файл для демонстрации системы: 300 анкет порции t4 (еще не загружена)
    с теми же ошибками, что и в ПР4; три идентификатора взяты из уже загруженной порции t3."""
    t4 = pd.read_csv(folder / "batch_t4.csv", low_memory=False)
    t3 = pd.read_csv(folder / "batch_t3.csv", usecols=["ResponseId"])
    pro = t4[(t4["MainBranch"] == "I am a developer by profession") & (t4["Employment"] == "Employed")
             & t4["ConvertedCompYearly"].between(1e4, 1e6)]
    bad = pro.sample(300, random_state=seed).reset_index(drop=True)
    bad.loc[[0, 1], "ResponseId"] = bad.loc[2, "ResponseId"]                 # 2 повтора
    bad.loc[3:5, "ResponseId"] = t3["ResponseId"].iloc[:3].to_numpy()      # 3 уже загружены
    bad.loc[6:10, "WorkExp"] = -3                                          # 5 отрицательный стаж
    bad.loc[11:14, ["Age", "WorkExp"]] = ["18-24 years old", 30]           # 4 стаж больше возраста
    bad.loc[15:17, "ConvertedCompYearly"] = 500                            # 3 доход вне диапазона
    bad.loc[20:44, "RemoteWork"] = "Fully remote, 4-day week"              # 25 неизвестная категория
    bad.loc[50:89, "OrgSize"] = np.nan                                     # 40 пропусков ключевого признака
    out = ROOT / "data" / "demo_time"
    out.mkdir(parents=True, exist_ok=True)
    bad.to_csv(out / "corrupted_batch.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(SRC.glob("batch_*.csv"))],
                    ignore_index=True)
    raw = raw.iloc[np.argsort(raw["ResponseId"].astype(int).to_numpy(), kind="stable")].reset_index(drop=True)
    rows = []
    for k, chunk in enumerate(np.array_split(np.arange(len(raw)), N), start=1):
        part = raw.iloc[chunk]
        f = OUT / f"batch_t{k}.csv"
        part.to_csv(f, index=False)
        ids = part["ResponseId"].astype(int)
        pro = part[(part["MainBranch"] == "I am a developer by profession") & (part["Employment"] == "Employed")]
        sal = pd.to_numeric(pro["ConvertedCompYearly"], errors="coerce")
        ok = sal.between(1_000, 1_000_000)
        rows.append({"file": f.name, "rows": len(part), "first_id": int(ids.min()), "last_id": int(ids.max()),
                     "professionals": len(pro), "with_salary": int(ok.sum()),
                     "salary_share_of_pro": round(float(ok.mean()), 3),
                     "us_share_with_salary": round(float((pro.loc[ok, "Country"] == "United States of America").mean()), 3),
                     "median_salary": float(sal[ok].median()),
                     "md5": hashlib.md5(f.read_bytes()).hexdigest()})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(ROOT / "data" / "manifest_time.csv", index=False)
    make_corrupted(OUT)
    trend = id_trend(ROOT / "data" / "raw" / "so_survey_2025.csv")
    (ROOT / "reports" / "time").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "time" / "id_trend.json").write_text(json.dumps(trend, ensure_ascii=False, indent=1))
    print(trend)


if __name__ == "__main__":
    main()
