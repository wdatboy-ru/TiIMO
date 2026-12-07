"""Версии моделей: models/model_vN.joblib + models/model_vN.json, указатель models/current.json.

Запуск: python src/registry.py show | use v1 | rollback
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CURRENT = MODELS / "current.json"


def card(version):
    return json.loads((MODELS / f"model_{version}.json").read_text(encoding="utf-8"))


def current_info():
    return json.loads(CURRENT.read_text(encoding="utf-8"))


def load_current():
    info = current_info()
    return joblib.load(ROOT / info["file"]), info


def load_pcr(version):
    """Линейная модель PCA + регрессия той же версии (для объяснений, требование C-02)."""
    return joblib.load(MODELS / f"pcr_{version}.joblib")


def meta(version):
    """«Вилка» и MAE на тесте ПР4 для версии: из ее карточки, у v1 из отчета ПР4."""
    c = card(version)
    if "band" in c:
        return c["band"], c["test_new"]["mae"]
    ev = json.loads((ROOT / "reports" / "evaluation" / "metrics.json").read_text())
    return ev["band"]["factors"], ev["accept"]["mae"]["value"]


def set_current(version, reason):
    old = current_info() if CURRENT.exists() else {}
    band, test_mae = meta(version)
    info = {"version": version, "file": f"models/model_{version}.joblib", "band": band, "test_mae": test_mae,
            "since": datetime.now().isoformat(timespec="seconds"), "reason": reason,
            "previous": old.get("previous") if old.get("version") == version else old.get("version")}
    CURRENT.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return info


def rollback():
    info = current_info()
    if not info.get("previous"):
        raise SystemExit("предыдущей версии нет, откатывать некуда")
    return set_current(info["previous"], f"откат с {info['version']}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
    if cmd == "use":
        print(set_current(sys.argv[2], "выбрана вручную"))
    elif cmd == "rollback":
        print(rollback())
    else:
        print(json.dumps(current_info(), ensure_ascii=False, indent=1))
