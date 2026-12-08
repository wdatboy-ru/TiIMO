"""Панель ключевых показателей (ПР5). Читает хранилище, поэтому после обработки
новой порции показатели обновляются без изменения кода.

Запуск: streamlit run src/dashboard.py
"""
import locale
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
import registry  # noqa: E402
import storage  # noqa: E402
from monitor import pca_reference, train_records  # noqa: E402
from interpret import describe  # noqa: E402

BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e"
locale.setlocale(locale.LC_NUMERIC, "ru_RU.UTF-8")
plt.rcParams.update({"axes.formatter.use_locale": True, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e2de",
                     "axes.axisbelow": True})


def num(v, d=0):
    return f"{v:,.{d}f}".replace(",", " ").replace(".", ",")


st.set_page_config(page_title="Доход ИТ-специалистов", layout="wide")
con = storage.connect()
batches = storage.read(con, "SELECT batch_id, loaded_at, model_version, rows_with_salary FROM batches "
                            "WHERE status = 'принята' ORDER BY loaded_at, rowid")
st.title("Доход ИТ-специалистов: показатели по порциям анкет")
if batches.empty:
    st.info("Принятых порций пока нет. Обработайте порцию: python src/process_batch.py ФАЙЛ")
    st.stop()

ids = list(batches["batch_id"])
cur_id = st.selectbox("Порция", ids, index=len(ids) - 1)
pos = ids.index(cur_id)
prev_id = ids[pos - 1] if pos else None
kpi = storage.read(con, "SELECT batch_id, kpi, value FROM kpi_history").pivot(
    index="batch_id", columns="kpi", values="value").reindex(ids)
row = batches.iloc[pos]
st.caption(f"Порция {cur_id} загружена {row['loaded_at'].replace('T', ' ')}, модель {row['model_version']}")

k, p = kpi.loc[cur_id], (kpi.loc[prev_id] if prev_id else None)


def delta(name, fmt=lambda v: num(v), rel=False):
    if p is None:
        return None
    d = k[name] - p[name]
    return f"{d / p[name]:+.1%}".replace(".", ",") if rel else fmt(d)


c = st.columns(6)
c[0].metric("Медианный доход, USD", num(k["median_usd"]), delta("median_usd", rel=True))
c[1].metric("Анкет с доходом", num(k["n_with_salary"]), delta("n_with_salary"))
c[2].metric("Получают < 75 % оценки", f"{k['under_share']:.1%}".replace(".", ","),
            delta("under_share", lambda v: f"{v * 100:+.1f}".replace(".", ",") + " п. п."), delta_color="inverse")
c[3].metric("Премия за опыт 10 / 2 года", f"×{k['exp_premium']:.2f}".replace(".", ","),
            delta("exp_premium", lambda v: f"{v:+.2f}".replace(".", ",")))
c[4].metric("Доля дисперсии 5 компонент", f"{k['pca_var_k']:.1%}".replace(".", ","),
            delta("pca_var_k", lambda v: f"{v * 100:+.1f}".replace(".", ",") + " п. п."))
c[5].metric("MAE модели, USD", num(k["model_mae"]), delta("model_mae", rel=True), delta_color="inverse")

st.subheader("Предупреждения")
mon = storage.read(con, "SELECT level, metric, value, threshold, status, reaction FROM monitoring "
                        "WHERE batch_id = ?", (cur_id,))
rejected = storage.read(con, "SELECT started_at, batch_id, message FROM run_log WHERE status = 'отклонена' "
                             "AND started_at <= (SELECT MAX(started_at) FROM run_log WHERE batch_id = ?)", (cur_id,))
retrains = storage.read(con, "SELECT started_at, batch_id, model_version, message FROM run_log "
                             "WHERE status = 'переобучение' AND batch_id = ?", (cur_id,))
bad = mon[mon["status"] != "норма"]
for r in bad.itertuples():
    (st.error if r.status == "переобучение" else st.warning)(
        f"{r.level}: {r.metric} = {num(r.value, 3)} (порог {r.threshold}) — {r.reaction}")
for r in rejected.itertuples():
    st.error(f"Порция {r.batch_id} отклонена при загрузке ({r.started_at.replace('T', ' ')}): {r.message}")
for r in retrains.itertuples():
    st.info(f"Переобучение после порции {r.batch_id}: {r.message}")
if bad.empty:
    st.success(f"Все {len(mon)} показателей мониторинга порции {cur_id} в пределах порогов")

left, right = st.columns(2)
x = range(len(ids))
labels = [b.replace("batch_0", "порция ").replace("batch_t", "порция t") for b in ids]
with left:
    st.subheader("Динамика показателей")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.6))
    a1.plot(x, kpi["median_usd"] / 1000, marker="o", color=BLUE, lw=2)
    a1.set_title("Медианный доход, тыс. USD", fontsize=9)
    med = kpi["median_usd"] / 1000
    a1.set_ylim(med.min() * 0.9, med.max() * 1.1)
    a2.plot(x, kpi["under_share"] * 100, marker="o", color=ORANGE, lw=2)
    a2.set_ylim(0, max(30, kpi["under_share"].max() * 120))
    a2.set_title("Получают < 75 % оценки, %", fontsize=9)
    for a in (a1, a2):
        a.set_xticks(list(x), labels, fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
with right:
    st.subheader("Качество модели и данных")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.6))
    a1.bar(x, kpi["model_mae"] / 1000, color=BLUE, width=0.6)
    a1.set_title("MAE, тыс. USD", fontsize=9)
    a1.set_ylim(0, max(40, kpi["model_mae"].max() / 1000 * 1.15))
    th = mon.loc[mon["metric"] == "MAE, USD", "threshold"]
    if len(th):
        lim = float(th.iloc[0].split()[-1]) / 1000
        a1.axhline(lim, color=ORANGE, ls="--", lw=1)
        a1.text(len(ids) - 0.6, lim + 0.6, "порог", fontsize=7, color=ORANGE, ha="right")
    a2.plot(x, kpi["psi_country"], marker="o", color=BLUE, lw=2, label="страна")
    a2.plot(x, kpi["psi_work_exp"], marker="o", color=AQUA, lw=2, label="опыт")
    a2.axhline(0.10, color=INK, ls=":", lw=1)
    a2.set_ylim(0, max(0.12, kpi[["psi_country", "psi_work_exp"]].max().max() * 1.2))
    a2.set_title("PSI признаков (предупреждение от 0,10)", fontsize=9)
    a2.legend(fontsize=7, frameon=False)
    for a in (a1, a2):
        a.set_xticks(list(x), labels, fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)

st.subheader("Кому нужно внимание: доход ниже 75 % рыночной оценки")
att = storage.read(con, "SELECT p.response_id, r.country, r.work_exp, r.dev_type, p.fact_usd, p.pred_usd, "
                        "p.low_usd, p.high_usd, p.low_accuracy FROM predictions p JOIN records r "
                        "ON r.batch_id = p.batch_id AND r.response_id = p.response_id "
                        "WHERE p.batch_id = ? AND p.fact_usd < 0.75 * p.pred_usd", (cur_id,))
att["ratio"] = att["fact_usd"] / att["pred_usd"]
n_all, n_low = len(att), int(att["low_accuracy"].sum())
att = att[att["low_accuracy"] == 0].sort_values("ratio").head(10)
st.caption(f"Таких анкет в порции {n_all}, из них {n_low} с пометкой «низкая точность» (малая страна или доход "
           "ниже 10 тыс. USD) проверяются вручную; ниже 10 анкет с наибольшим разрывом среди надежных прогнозов")
st.dataframe(pd.DataFrame({
    "Анкета": att["response_id"], "Страна": att["country"],
    "Опыт, лет": att["work_exp"].map(lambda v: "—" if pd.isna(v) else num(v)),
    "Роль": att["dev_type"], "Доход, USD": att["fact_usd"].map(num), "Оценка, USD": att["pred_usd"].map(num),
    "Вилка, USD": [f"{num(a)} – {num(b)}" for a, b in zip(att["low_usd"], att["high_usd"])],
    "Доход / оценка": att["ratio"].map(lambda v: num(v, 2))}), hide_index=True, use_container_width=True)

lc, rc = st.columns(2)
with lc:
    st.subheader("Медианный доход по странам (от 30 анкет)")
    ck = storage.read(con, "SELECT country, n, median_usd FROM country_kpi WHERE batch_id = ? AND n >= 30 "
                           "ORDER BY median_usd DESC", (cur_id,))
    if prev_id:
        pk = storage.read(con, "SELECT country, median_usd AS prev FROM country_kpi WHERE batch_id = ?", (prev_id,))
        ck = ck.merge(pk, on="country", how="left")
        ck["Изменение"] = (ck["median_usd"] / ck["prev"] - 1).map(lambda v: f"{v:+.1%}".replace(".", ","))
    st.dataframe(ck.rename(columns={"country": "Страна", "n": "Анкет", "median_usd": "Медиана, USD"})
                 .drop(columns=["prev"], errors="ignore").assign(**{"Медиана, USD": lambda d: d["Медиана, USD"].map(num)}),
                 hide_index=True, use_container_width=True)
with rc:
    st.subheader("Версии модели и журнал")
    mv = storage.read(con, "SELECT version, trained_at, train_rows, decision FROM model_versions")
    st.dataframe(mv.rename(columns={"version": "Версия", "trained_at": "Обучена", "train_rows": "Анкет",
                                    "decision": "Решение"}), hide_index=True, use_container_width=True)
    log = storage.read(con, "SELECT started_at, batch_id, status, rows, duration_s, model_version FROM run_log "
                            "ORDER BY run_id DESC LIMIT 6")
    st.dataframe(log.rename(columns={"started_at": "Время", "batch_id": "Порция", "status": "Статус",
                                     "rows": "Строк", "duration_s": "Секунд", "model_version": "Модель"}),
                 hide_index=True, use_container_width=True)

st.subheader("Что распределяет доход: линейная модель на главных компонентах")
model, info = registry.load_current()
pca, total = pca_reference(model, train_records())
desc = pd.DataFrame(describe(registry.load_pcr(info["version"])))
desc = desc.reindex(desc["effect_1sd"].abs().sort_values(ascending=False).index).head(8)
mae_lin = k.get("pcr_mae", float("nan"))
share = f"{total:.1%}".replace(".", ",")
st.caption(f"Модель PCA + линейная регрессия ({info['version']}, 14 компонент) объясняет прогноз; MAE на порции "
           f"{num(mae_lin)} USD против {num(k['model_mae'])} у итоговой модели. Пять компонент описывают "
           f"{share} разброса признаков обучающей выборки")
st.dataframe(pd.DataFrame({
    "Компонента": desc["pc"], "Доля дисперсии": desc["var"].map(lambda v: f"{v:.1%}".replace(".", ",")),
    "Доход при +1 ст. откл.": desc["effect_1sd"].map(lambda v: f"{v:+.1%}".replace(".", ",")),
    "Наибольшие нагрузки": desc["top"].str.replace(".", ",", regex=False)}), hide_index=True, use_container_width=True)
