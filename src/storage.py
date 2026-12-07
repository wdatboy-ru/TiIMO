"""Хранилище системы в SQLite (ПР5).

Четыре группы данных: анкеты порций (records), предсказания с версией модели
(predictions), история показателей (kpi_history, country_kpi, monitoring) и журнал
запусков (run_log). Первичные ключи вида «порция + анкета» делают повторную
обработку порции идемпотентной: старые строки порции удаляются и пишутся заново.
"""
import os
import sqlite3
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
P = yaml.safe_load((ROOT / "params.yaml").read_text())["system"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS batches (
  batch_id TEXT PRIMARY KEY, file TEXT, md5 TEXT, loaded_at TEXT,
  rows_raw INTEGER, rows_pro INTEGER, rows_with_salary INTEGER, status TEXT, model_version TEXT);
CREATE TABLE IF NOT EXISTS raw_ids (
  batch_id TEXT, response_id INTEGER, PRIMARY KEY (batch_id, response_id));
CREATE TABLE IF NOT EXISTS records (
  batch_id TEXT, response_id INTEGER, part TEXT, country TEXT, dev_type TEXT,
  work_exp REAL, years_code REAL, age REAL, edu_level REAL, org_size_log REAL, remote REAL,
  manager REAL, n_languages REAL, lang_go REAL, lang_bash REAL, lang_php REAL, log_salary REAL,
  PRIMARY KEY (batch_id, response_id));
CREATE TABLE IF NOT EXISTS predictions (
  batch_id TEXT, response_id INTEGER, model_version TEXT, pred_usd REAL, low_usd REAL,
  high_usd REAL, fact_usd REAL, low_accuracy INTEGER, pcr_usd REAL,
  pc1 REAL, pc2 REAL, pc3 REAL, pc4 REAL, pc5 REAL,
  PRIMARY KEY (batch_id, response_id, model_version));
CREATE TABLE IF NOT EXISTS kpi_history (
  batch_id TEXT, kpi TEXT, value REAL, model_version TEXT, PRIMARY KEY (batch_id, kpi));
CREATE TABLE IF NOT EXISTS country_kpi (
  batch_id TEXT, country TEXT, n INTEGER, median_usd REAL, PRIMARY KEY (batch_id, country));
CREATE TABLE IF NOT EXISTS monitoring (
  batch_id TEXT, level TEXT, metric TEXT, value REAL, threshold TEXT, status TEXT, reaction TEXT,
  PRIMARY KEY (batch_id, metric));
CREATE TABLE IF NOT EXISTS run_log (
  run_id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT, batch_id TEXT, file TEXT,
  status TEXT, rows INTEGER, duration_s REAL, model_version TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS model_versions (
  version TEXT PRIMARY KEY, trained_at TEXT, train_rows INTEGER, data TEXT, holdout TEXT,
  mae_new REAL, mae_cur REAL, bias_new REAL, bias_cur REAL, test_mae_new REAL, test_mae_cur REAL,
  decision TEXT);
"""
BATCH_TABLES = ["raw_ids", "records", "predictions", "kpi_history", "country_kpi", "monitoring"]


def db_path():
    return Path(os.environ.get("SALARY_DB", ROOT / P["db"]))


def connect(path=None):
    path = Path(path or db_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def write_batch(con, table, df):
    """INSERT OR REPLACE по первичному ключу; старые строки порции перед этим удаляются."""
    if df.empty:
        return
    for b in df["batch_id"].unique():
        con.execute(f"DELETE FROM {table} WHERE batch_id = ?", (b,))
    cols = list(df.columns)
    con.executemany(f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                    df.astype(object).where(df.notna(), None).itertuples(index=False, name=None))


def read(con, sql, params=()):
    return pd.read_sql_query(sql, con, params=params)
