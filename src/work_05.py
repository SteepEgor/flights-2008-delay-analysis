# %% [markdown]
# # Компьютерная работа № 5. Сравнительный анализ пунктуальности по времени, аэропортам, маршрутам и перевозчикам
#
# **Цель работы** — освоить групповой анализ эксплуатационных показателей авиарейсов, сравнить распределения
# задержек и статусы выполнения рейсов, исследовать влияние состава групп на результаты ранжирования.
#
# **Исходные данные.**
# * `data/processed/flights_2008_quality_checked.parquet` — все 70 000 запланированных рейсов для анализа
#   отмен и перенаправлений;
# * `data/processed/flights_2008_delay_analysis.parquet` — аналитическая выборка 68 417 выполненных
#   неперенаправленных рейсов с известными задержками (результат работ № 3–4).
#
# Совокупности не взаимозаменяемы: доля отмен считается по всем запланированным рейсам, а показатели
# задержек — по выполненным неперенаправленным рейсам. Минимальный размер группы для ранжирования —
# `MIN_GROUP_SIZE = 1000` рейсов, минимальный размер ячейки «маршрут — месяц» — `MIN_CELL_SIZE = 100`.
# Для направленных маршрутов порог 1000 на учебной выборке 70 000 строк недостижим (максимум 137
# рейсов на маршрут), поэтому для маршрутов используется явно указанный учебный порог
# `MIN_ROUTE_GROUP_SIZE = 50` рейсов.
#
# **Индивидуальное задание** — вариант 1 «Внутрисуточная пунктуальность аэропорта».
# Дополнительно выполнено задание повышенной сложности: интервал Уилсона и блочный bootstrap по дням.

# %%
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
from IPython.display import display

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 170)
pd.set_option("display.max_rows", 120)

plt.rcParams["figure.figsize"] = (11, 5)
plt.rcParams["font.size"] = 11
plt.rcParams["axes.grid"] = True

BASE = Path.cwd()
if not (BASE / "data").is_dir():
    BASE = BASE.parent

PROCESSED_DIR = BASE / "data" / "processed"
REPORTS_DIR = BASE / "reports"
FIGURES_DIR = BASE / "figures"
for directory in (REPORTS_DIR, FIGURES_DIR):
    directory.mkdir(parents=True, exist_ok=True)

MIN_GROUP_SIZE = 1000
MIN_CELL_SIZE = 100
MIN_ROUTE_GROUP_SIZE = 50
RANDOM_STATE = 42



def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=160, bbox_inches="tight")
    plt.show()


# %% [markdown]
# ## Шаг 1–2. Загрузка файлов и проверка структуры
#
# Проверяем обязательные поля и то, что аналитическая выборка содержит только выполненные
# неперенаправленные рейсы с конечными задержками. Формируем признаки `Route`, `ArrivalDelayed15`
# (задержка прибытия ≥ 15 мин) и `ArrivalDelayed60` (≥ 60 мин).

# %%
all_df = pd.read_parquet(PROCESSED_DIR / "flights_2008_quality_checked.parquet")
analysis_df = pd.read_parquet(PROCESSED_DIR / "flights_2008_delay_analysis.parquet")

required_analysis = {
    "FlightDate", "Month", "DayOfWeek", "ScheduledDepartureHour", "UniqueCarrier",
    "Origin", "Dest", "DepDelay", "ArrDelay", "Cancelled", "Diverted",
}
required_all = {"Cancelled", "Diverted", "UniqueCarrier"}

for name, frame, required in [
    ("all_df", all_df, required_all),
    ("analysis_df", analysis_df, required_analysis),
]:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{name}: отсутствуют поля {sorted(missing)}")

if analysis_df.empty:
    raise ValueError("Аналитическая выборка пуста.")

analysis_df["FlightDate"] = pd.to_datetime(analysis_df["FlightDate"], errors="coerce")
for column in ["DepDelay", "ArrDelay"]:
    analysis_df[column] = pd.to_numeric(analysis_df[column], errors="coerce")

valid_analysis = (
    analysis_df["Cancelled"].eq(0)
    & analysis_df["Diverted"].eq(0)
    & np.isfinite(analysis_df["DepDelay"])
    & np.isfinite(analysis_df["ArrDelay"])
)
if not valid_analysis.all():
    raise ValueError("Аналитический файл содержит недопустимые статусы или пропуски задержек.")

analysis_df["Route"] = (
    analysis_df["Origin"].astype("string") + "-" + analysis_df["Dest"].astype("string")
)
analysis_df["ArrivalDelayed15"] = analysis_df["ArrDelay"] >= 15
analysis_df["ArrivalDelayed60"] = analysis_df["ArrDelay"] >= 60

print("Записей в файле контроля качества:", len(all_df))
print("Рейсов в аналитической выборке:", len(analysis_df))
print("Исключено при формировании аналитической выборки:", len(all_df) - len(analysis_df),
      f"({(len(all_df) - len(analysis_df)) / len(all_df) * 100:.2f}%)")
print("Период аналитической выборки:", analysis_df["FlightDate"].min().date(),
      "—", analysis_df["FlightDate"].max().date())
print("Число календарных дат:", analysis_df["FlightDate"].dt.normalize().nunique())


# %% [markdown]
# ## Шаг 3. Универсальная функция расчёта групповых показателей
#
# Одна функция `summarize_delays` возвращает единый набор показателей для любой группировки:
# число рейсов — знаменатель, среднее, медиану, 90-й и 95-й процентили задержки прибытия,
# число и долю задержек ≥ 15 и ≥ 60 мин, признак достаточности размера группы.

# %%
def summarize_delays(frame, group_columns):
    if isinstance(group_columns, str):
        group_columns = [group_columns]

    summary = (
        frame.groupby(group_columns, dropna=False, observed=True)
        .agg(
            n_flights=("ArrDelay", "size"),
            mean_dep_delay=("DepDelay", "mean"),
            mean_arr_delay=("ArrDelay", "mean"),
            median_arr_delay=("ArrDelay", "median"),
            p90_arr_delay=("ArrDelay", lambda x: x.quantile(0.90)),
            p95_arr_delay=("ArrDelay", lambda x: x.quantile(0.95)),
            delayed15_count=("ArrivalDelayed15", "sum"),
            delayed15_share=("ArrivalDelayed15", "mean"),
            delayed60_share=("ArrivalDelayed60", "mean"),
        )
        .reset_index()
    )

    summary["delayed15_percent"] = summary["delayed15_share"] * 100
    summary["delayed60_percent"] = summary["delayed60_share"] * 100
    summary["eligible_for_ranking"] = summary["n_flights"] >= MIN_GROUP_SIZE
    return summary


carrier_summary = summarize_delays(analysis_df, "UniqueCarrier")
display(carrier_summary.sort_values("n_flights", ascending=False).round(2))
print("Сумма n_flights по перевозчикам:", int(carrier_summary["n_flights"].sum()),
      "| len(analysis_df):", len(analysis_df),
      "| совпадение:", int(carrier_summary["n_flights"].sum()) == len(analysis_df))


# %% [markdown]
# ## Шаг 4. Анализ по месяцам и дням недели

# %%
monthly_summary = summarize_delays(analysis_df, "Month").sort_values("Month")
weekday_summary = summarize_delays(analysis_df, "DayOfWeek").sort_values("DayOfWeek")

display(monthly_summary.round(2))
display(weekday_summary.round(2))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(monthly_summary["Month"], monthly_summary["mean_arr_delay"], marker="o", label="Среднее")
axes[0].plot(monthly_summary["Month"], monthly_summary["median_arr_delay"], marker="s", label="Медиана")
axes[0].plot(monthly_summary["Month"], monthly_summary["p90_arr_delay"], marker="^", label="90-й процентиль")
axes[0].set_title("Задержка прибытия по месяцам")
axes[0].set_xlabel("Месяц")
axes[0].set_ylabel("Задержка, мин")
axes[0].set_xticks(range(1, 13))
axes[0].legend()

axes[1].bar(weekday_summary["DayOfWeek"], weekday_summary["delayed15_percent"], color="steelblue")
axes[1].set_title("Доля задержек ≥ 15 минут по дням недели")
axes[1].set_xlabel("День недели: 1 — понедельник, 7 — воскресенье")
axes[1].set_ylabel("Доля рейсов, %")
axes[1].set_xticks(range(1, 8))
fig.tight_layout()
save_figure("work_05_calendar_comparison.png")

max_mean_month = int(monthly_summary.loc[monthly_summary["mean_arr_delay"].idxmax(), "Month"])
max_p90_month = int(monthly_summary.loc[monthly_summary["p90_arr_delay"].idxmax(), "Month"])
print("Месяц максимума среднего:", max_mean_month,
      "| месяц максимума 90-го процентиля:", max_p90_month)
print("Максимальная и минимальная доля ≥ 15 мин по дням недели:",
      round(weekday_summary["delayed15_percent"].max(), 2),
      round(weekday_summary["delayed15_percent"].min(), 2))


# %% [markdown]
# ## Шаг 5. Анализ по плановому часу отправления
#
# Группировка выполняется по плановому часу (`ScheduledDepartureHour`), а не по фактическому:
# фактический час зависит от задержки и создал бы искусственную связь.

# %%
valid_hour_mask = (
    analysis_df["ScheduledDepartureHour"].notna()
    & analysis_df["ScheduledDepartureHour"].between(0, 23)
)
hour_df = analysis_df.loc[valid_hour_mask].copy()
hourly_summary = summarize_delays(hour_df, "ScheduledDepartureHour").sort_values("ScheduledDepartureHour")
display(hourly_summary.round(2))

fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
axes[0].bar(hourly_summary["ScheduledDepartureHour"], hourly_summary["n_flights"], color="gray")
axes[0].set_title("Число рейсов по плановому часу отправления")
axes[0].set_ylabel("Число рейсов")
axes[1].plot(hourly_summary["ScheduledDepartureHour"], hourly_summary["delayed15_percent"],
             marker="o", color="darkorange")
axes[1].set_title("Доля задержек прибытия ≥ 15 минут")
axes[1].set_xlabel("Плановый час отправления, местное время")
axes[1].set_ylabel("Доля рейсов, %")
axes[1].set_xticks(range(24))
for ax in axes:
    ax.grid(alpha=0.3)
save_figure("work_05_hourly_comparison.png")

print("Строк без корректного планового часа:", int((~valid_hour_mask).sum()))
print(hourly_summary[["ScheduledDepartureHour", "n_flights", "mean_arr_delay",
                      "median_arr_delay", "p90_arr_delay", "delayed15_percent"]].round(1).to_string(index=False))


# %% [markdown]
# ## Шаг 6. Сравнение аэропортов отправления и назначения

# %%
origin_summary = summarize_delays(analysis_df, "Origin")
destination_summary = summarize_delays(analysis_df, "Dest")

origin_ranked = origin_summary.loc[
    origin_summary["eligible_for_ranking"] & origin_summary["Origin"].notna()
].copy()
destination_ranked = destination_summary.loc[
    destination_summary["eligible_for_ranking"] & destination_summary["Dest"].notna()
].copy()

display(origin_ranked.sort_values("mean_dep_delay", ascending=False).head(20).round(2))
display(destination_ranked.sort_values("delayed15_percent", ascending=False).head(20).round(2))

print("Аэропортов отправления всего / прошли порог:",
      len(origin_summary), "/", len(origin_ranked))
print("Аэропортов назначения всего / прошли порог:",
      len(destination_summary), "/", len(destination_ranked))

top_destinations = (
    destination_ranked.nlargest(15, "n_flights").sort_values("delayed15_percent")
)
plt.figure(figsize=(11, 7))
plt.barh(top_destinations["Dest"].astype(str), top_destinations["delayed15_percent"], color="darkorange")
plt.title("Доля задержек прибытия ≥ 15 минут: 15 крупнейших аэропортов назначения")
plt.xlabel("Доля рейсов аналитической выборки, %")
plt.ylabel("Аэропорт назначения")
plt.grid(axis="x", alpha=0.3)
save_figure("work_05_destination_comparison.png")

top_origins_chart = origin_ranked.nlargest(15, "n_flights").sort_values("mean_dep_delay")
plt.figure(figsize=(11, 7))
plt.barh(top_origins_chart["Origin"].astype(str), top_origins_chart["mean_dep_delay"], color="steelblue")
plt.title("Средняя задержка отправления: 15 крупнейших аэропортов отправления")
plt.xlabel("Средняя задержка отправления, мин")
plt.ylabel("Аэропорт отправления")
plt.grid(axis="x", alpha=0.3)
save_figure("work_05_origin_comparison.png")


# %% [markdown]
# ## Шаг 7. Сравнение маршрутов

# %%
route_summary = summarize_delays(analysis_df, "Route")
route_summary["eligible_for_ranking"] = route_summary["n_flights"] >= MIN_ROUTE_GROUP_SIZE
route_ranked = route_summary.loc[
    route_summary["eligible_for_ranking"] & route_summary["Route"].notna()
].copy()
display(route_ranked.sort_values("delayed15_percent", ascending=False).head(20).round(2))

route_carrier_counts = (
    analysis_df.groupby("Route", observed=True)["UniqueCarrier"]
    .nunique()
    .rename("n_carriers")
    .reset_index()
)
route_summary = route_summary.merge(
    route_carrier_counts, on="Route", how="left", validate="one_to_one"
)
route_ranked = route_ranked.merge(
    route_carrier_counts, on="Route", how="left", validate="one_to_one"
)
display(route_summary.sort_values("n_flights", ascending=False).head(20).round(2))
print("Максимальное число рейсов на направленном маршруте:",
      int(route_summary["n_flights"].max()))
print("Маршрутов всего / прошли учебный порог", MIN_ROUTE_GROUP_SIZE, "рейсов:",
      len(route_summary), "/", len(route_ranked))
top20_routes = route_ranked.sort_values("delayed15_percent", ascending=False).head(20)
print("В топ-20 по доле задержек маршрутов с одним перевозчиком:",
      int((top20_routes["n_carriers"] == 1).sum()), "из", len(top20_routes))
print("Маршрутов в топ-20 по доле задержек с числом перевозчиков 1 / 2 / 3+:",
      top20_routes["n_carriers"].clip(upper=3).value_counts().sort_index().to_dict())


# %% [markdown]
# ## Шаг 8. Сравнение ранжирований перевозчиков

# %%
carrier_ranked = carrier_summary.loc[
    carrier_summary["eligible_for_ranking"] & carrier_summary["UniqueCarrier"].notna()
].copy()
ranking_columns = ["mean_arr_delay", "median_arr_delay", "p90_arr_delay", "delayed15_percent"]
for column in ranking_columns:
    carrier_ranked["rank_" + column] = carrier_ranked[column].rank(method="min", ascending=True)

carrier_ranking_display = carrier_ranked[
    ["UniqueCarrier", "n_flights"] + ranking_columns + ["rank_" + c for c in ranking_columns]
].sort_values("rank_delayed15_percent")
display(carrier_ranking_display.round(2))
carrier_ranking_display.to_csv(REPORTS_DIR / "work_05_carrier_ranking.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 7))
ax.scatter(carrier_ranked["mean_arr_delay"], carrier_ranked["delayed15_percent"],
           s=carrier_ranked["n_flights"] / 40, alpha=0.6, color="steelblue")
for _, row in carrier_ranked.iterrows():
    ax.annotate(row["UniqueCarrier"], (row["mean_arr_delay"], row["delayed15_percent"]),
                textcoords="offset points", xytext=(5, 5), fontsize=9)
ax.set_title("Перевозчики: средняя задержка прибытия и доля задержек ≥ 15 мин")
ax.set_xlabel("Средняя задержка прибытия, мин")
ax.set_ylabel("Доля рейсов с задержкой ≥ 15 мин, %")
ax.grid(alpha=0.3)
save_figure("work_05_carrier_ranking.png")

rank_correlation = carrier_ranked[[
    "rank_mean_arr_delay", "rank_median_arr_delay", "rank_p90_arr_delay", "rank_delayed15_percent"
]].corr(method="spearman")
display(rank_correlation.round(2))
print("Число перевозчиков в ранжировании:", len(carrier_ranked))


# %% [markdown]
# ## Шаг 9. Анализ отмен и перенаправлений
#
# Используется файл контроля качества (`all_df`) — все 70 000 запланированных рейсов.
# Строки с отсутствующим/некорректным статусом или одновременной отменой и перенаправлением
# исключаются из знаменателя.

# %%
valid_status = (
    all_df["Cancelled"].isin([0, 1])
    & all_df["Diverted"].isin([0, 1])
    & ~(all_df["Cancelled"].eq(1) & all_df["Diverted"].eq(1))
)
status_df = all_df.loc[valid_status].copy()
status_df["CompletedNormally"] = status_df["Cancelled"].eq(0) & status_df["Diverted"].eq(0)

status_summary = (
    status_df.groupby("UniqueCarrier", dropna=False, observed=True)
    .agg(
        n_status_known=("Cancelled", "size"),
        cancelled_count=("Cancelled", "sum"),
        diverted_count=("Diverted", "sum"),
        completed_count=("CompletedNormally", "sum"),
    )
    .reset_index()
)
status_summary["cancelled_percent"] = 100 * status_summary["cancelled_count"] / status_summary["n_status_known"]
status_summary["diverted_percent"] = 100 * status_summary["diverted_count"] / status_summary["n_status_known"]

excluded_status_counts = (
    all_df.loc[~valid_status]
    .groupby("UniqueCarrier", dropna=False, observed=True)
    .size()
    .rename("excluded_status_rows")
    .reset_index()
)
status_summary = status_summary.merge(
    excluded_status_counts, on="UniqueCarrier", how="outer", validate="one_to_one"
)
status_summary["excluded_status_rows"] = status_summary["excluded_status_rows"].fillna(0).astype(int)
display(status_summary.sort_values("n_status_known", ascending=False).round(2))

print("Строк с некорректным или противоречивым статусом:", int((~valid_status).sum()))
print("Сумма n_status_known + excluded_status_rows:",
      int(status_summary["n_status_known"].sum() + status_summary["excluded_status_rows"].sum()),
      "| len(all_df):", len(all_df))
print("completed + cancelled + diverted == n_status_known во всех строках:",
      bool((status_summary["completed_count"] + status_summary["cancelled_count"]
            + status_summary["diverted_count"] == status_summary["n_status_known"]).all()))
print("Общая доля отмен, %:", round(status_df["Cancelled"].mean() * 100, 2),
      "| перенаправлений, %:", round(status_df["Diverted"].mean() * 100, 2))


# %% [markdown]
# ## Шаг 10. Объединённая таблица показателей перевозчиков

# %%
carrier_dashboard = carrier_summary.merge(
    status_summary, on="UniqueCarrier", how="outer", validate="one_to_one"
)
display(carrier_dashboard.sort_values("n_status_known", ascending=False).round(2))

print("Три крупнейших перевозчика по числу рейсов с известным статусом:")
print(carrier_dashboard.sort_values("n_status_known", ascending=False)[
    ["UniqueCarrier", "n_status_known", "n_flights", "cancelled_percent",
     "diverted_percent", "delayed15_percent"]
].head(3).round(2).to_string(index=False))


# %% [markdown]
# ## Шаг 11. Сравнение двух перевозчиков на общей маршрутно-календарной структуре
#
# Прямая стандартизация по общим ячейкам «маршрут — месяц»: в каждой ячейке у обоих перевозчиков
# должно быть не менее 100 рейсов. Веса ячеек одинаковы для обоих перевозчиков.

# %%
selected_carriers = (
    analysis_df["UniqueCarrier"].dropna().value_counts().head(2).index.tolist()
)
standardized_comparison = pd.DataFrame()
standardization_cells = pd.DataFrame()

if len(selected_carriers) < 2:
    print("Для сравнения необходимы хотя бы два перевозчика.")
else:
    pair_df = analysis_df.loc[
        analysis_df["UniqueCarrier"].isin(selected_carriers)
        & analysis_df["Route"].notna()
        & analysis_df["Month"].between(1, 12)
    ].copy()

    cell_summary = (
        pair_df.groupby(["Route", "Month", "UniqueCarrier"], observed=True)
        .agg(n=("ArrDelay", "size"), p=("ArrivalDelayed15", "mean"))
        .reset_index()
    )
    all_cell_sizes = (
        analysis_df.groupby(["Route", "Month", "UniqueCarrier"], observed=True)
        .size()
    )
    n_wide = cell_summary.pivot(index=["Route", "Month"], columns="UniqueCarrier", values="n").reindex(columns=selected_carriers)
    p_wide = cell_summary.pivot(index=["Route", "Month"], columns="UniqueCarrier", values="p").reindex(columns=selected_carriers)

    common_raw = n_wide.dropna(how="any")
    common_mask = n_wide.ge(MIN_CELL_SIZE).all(axis=1)
    n_common = n_wide.loc[common_mask].copy()
    p_common = p_wide.loc[common_mask].copy()

    diagnostics = pd.DataFrame([
        {"metric": "selected_carriers", "value": ", ".join(selected_carriers)},
        {"metric": "max_cell_size_any_carrier_route_month", "value": int(all_cell_sizes.max())},
        {"metric": "common_route_month_cells", "value": int(len(common_raw))},
        {"metric": "common_cells_ge_10", "value": int(n_wide.ge(10).all(axis=1).sum())},
        {"metric": "common_cells_ge_50", "value": int(n_wide.ge(50).all(axis=1).sum())},
        {"metric": "common_cells_ge_100", "value": int(common_mask.sum())},
        {"metric": "max_min_common_cell_size", "value": int(common_raw.min(axis=1).max()) if len(common_raw) else 0},
        {"metric": "standardization_min_cell_size", "value": MIN_CELL_SIZE},
    ])
    display(diagnostics)
    diagnostics.to_csv(REPORTS_DIR / "work_05_standardization_diagnostics.csv", index=False)

    if n_common.empty:
        print("Нет общих ячеек достаточного размера. Стандартизованное сравнение не выполняется.")
    else:
        pooled_counts = n_common.sum(axis=1)
        weights = pooled_counts / pooled_counts.sum()
        standardization_cells = (
            n_common.add_prefix("n_").join(p_common.add_prefix("p_")).assign(weight=weights).reset_index()
        )
        comparison_rows = []
        for carrier in selected_carriers:
            carrier_rows = analysis_df.loc[analysis_df["UniqueCarrier"].eq(carrier)]
            common_n = int(n_common[carrier].sum())
            common_delayed = (n_common[carrier] * p_common[carrier]).sum()
            comparison_rows.append({
                "UniqueCarrier": carrier,
                "n_all_analysis": len(carrier_rows),
                "raw_all_percent": carrier_rows["ArrivalDelayed15"].mean() * 100,
                "n_common_cells": common_n,
                "common_coverage_percent": 100 * common_n / len(carrier_rows),
                "raw_common_percent": 100 * common_delayed / common_n,
                "standardized_percent": 100 * (weights * p_common[carrier]).sum(),
            })
        standardized_comparison = pd.DataFrame(comparison_rows)
        display(standardized_comparison.round(2))
        print("Выбранные перевозчики:", selected_carriers)
        print("Число общих ячеек «маршрут — месяц»:", len(n_common))


# %% [markdown]
# ## Шаг 12. Проверка устойчивости к порогу размера группы

# %%
sensitivity_rows = []
for min_size in [100, 500, 1000, 5000]:
    eligible = origin_summary.loc[
        origin_summary["Origin"].notna() & (origin_summary["n_flights"] >= min_size)
    ]
    top_airports = (
        eligible.nlargest(5, "delayed15_percent")["Origin"].astype(str).tolist()
    )
    sensitivity_rows.append({
        "minimum_group_size": min_size,
        "n_eligible_airports": len(eligible),
        "top5_by_delayed15": ", ".join(top_airports),
    })
sensitivity_table = pd.DataFrame(sensitivity_rows)
display(sensitivity_table)


# %% [markdown]
# ## Шаг 13. Сохранение результатов

# %%
tables_to_save = {
    "monthly_summary": monthly_summary,
    "weekday_summary": weekday_summary,
    "hourly_summary": hourly_summary,
    "origin_summary": origin_summary,
    "destination_summary": destination_summary,
    "route_summary": route_summary,
    "carrier_summary": carrier_ranked,
    "status_summary": status_summary,
    "carrier_dashboard": carrier_dashboard,
    "group_size_sensitivity": sensitivity_table,
}
for name, table in tables_to_save.items():
    table.to_csv(REPORTS_DIR / f"work_05_{name}.csv", index=False)

carrier_summary.to_csv(REPORTS_DIR / "work_05_carrier_summary_all_groups.csv", index=False)
if not standardized_comparison.empty:
    standardized_comparison.to_csv(REPORTS_DIR / "work_05_standardized_comparison.csv", index=False)
    standardization_cells.to_csv(REPORTS_DIR / "work_05_standardization_cells.csv", index=False)
print("Сохранено таблиц work_05_*:", len(tables_to_save) + 3)


# %% [markdown]
# ## Индивидуальное задание. Вариант 1. Внутрисуточная пунктуальность аэропорта
#
# Выбирается крупнейший аэропорт отправления (по числу рейсов аналитической выборки), для него
# строится внутрисуточный профиль и сравнивается с общим профилем. Затем анализ повторяется
# для двух крупнейших перевозчиков этого аэропорта.

# %%
variant_airport = str(
    origin_ranked.sort_values("n_flights", ascending=False)["Origin"].iloc[0]
)
airport_df = analysis_df.loc[
    analysis_df["Origin"].eq(variant_airport)
    & analysis_df["ScheduledDepartureHour"].notna()
    & analysis_df["ScheduledDepartureHour"].between(0, 23)
].copy()
airport_carriers = airport_df["UniqueCarrier"].value_counts().head(2).index.tolist()

airport_hourly = summarize_delays(airport_df, "ScheduledDepartureHour").sort_values("ScheduledDepartureHour")
airport_hourly["group"] = f"Аэропорт {variant_airport}"
hourly_summary["group"] = "Вся аналитическая выборка"
variant_parts = [hourly_summary.copy(), airport_hourly.copy()]

for carrier in airport_carriers:
    carrier_hourly = summarize_delays(
        airport_df.loc[airport_df["UniqueCarrier"].eq(carrier)], "ScheduledDepartureHour"
    ).sort_values("ScheduledDepartureHour")
    carrier_hourly["group"] = f"{variant_airport}: {carrier}"
    variant_parts.append(carrier_hourly)

variant_hourly = pd.concat(variant_parts, ignore_index=True)
variant_hourly.to_csv(REPORTS_DIR / "work_05_variant_airport_hourly.csv", index=False)
display(variant_hourly[["group", "ScheduledDepartureHour", "n_flights", "mean_arr_delay",
                        "median_arr_delay", "p90_arr_delay", "delayed15_percent"]].round(1))

fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
for label, frame in [
    ("Вся выборка", hourly_summary),
    (f"Аэропорт {variant_airport}", airport_hourly),
]:
    axes[0].plot(frame["ScheduledDepartureHour"], frame["delayed15_percent"], marker="o", label=label)
axes[0].set_title("Доля задержек ≥ 15 мин: общий профиль и аэропорт")
axes[0].set_xlabel("Плановый час отправления, ч")
axes[0].set_ylabel("Доля рейсов, %")
axes[0].set_xticks(range(0, 24, 2))
axes[0].legend()

airport_only_hourly = summarize_delays(airport_df, "ScheduledDepartureHour").sort_values("ScheduledDepartureHour")
axes[1].plot(airport_only_hourly["ScheduledDepartureHour"], airport_only_hourly["delayed15_percent"],
             marker="o", label=f"{variant_airport}: все перевозчики", color="black")
for carrier in airport_carriers:
    carrier_hourly = summarize_delays(
        airport_df.loc[airport_df["UniqueCarrier"].eq(carrier)], "ScheduledDepartureHour"
    ).sort_values("ScheduledDepartureHour")
    axes[1].plot(carrier_hourly["ScheduledDepartureHour"], carrier_hourly["delayed15_percent"],
                 marker="o", label=f"{variant_airport}: {carrier}")
axes[1].set_title(f"Внутрисуточный профиль аэропорта {variant_airport} и его перевозчиков")
axes[1].set_xlabel("Плановый час отправления, ч")
axes[1].set_xticks(range(0, 24, 2))
axes[1].legend()
fig.tight_layout()
save_figure("work_05_variant_airport_hourly.png")

print("Выбранный аэропорт:", variant_airport, "| рейсов в выборке:", len(airport_df))
print("Два крупнейших перевозчика аэропорта:", airport_carriers)
print("Средняя задержка прибытия в аэропорту и в целом, мин:",
      round(airport_df["ArrDelay"].mean(), 2), "/", round(analysis_df["ArrDelay"].mean(), 2))
print("Доля задержек ≥ 15 мин в аэропорту и в целом, %:",
      round(airport_df["ArrivalDelayed15"].mean() * 100, 2), "/",
      round(analysis_df["ArrivalDelayed15"].mean() * 100, 2))


# %% [markdown]
# ## Дополнительное задание. Интервалы неопределённости и зависимость наблюдений
#
# Для доли задержек прибытия ≥ 15 мин в аналитической выборке рассчитываются 95%-й интервал
# Уилсона и блочный bootstrap по календарным дням (выборка целых дней с возвращением).

# %%
def wilson_interval(successes, total, z=1.96):
    p_hat = successes / total
    denominator = 1 + z ** 2 / total
    center = (p_hat + z ** 2 / (2 * total)) / denominator
    half = (z / denominator) * np.sqrt(
        p_hat * (1 - p_hat) / total + z ** 2 / (4 * total ** 2)
    )
    return center - half, center + half


p_hat = float(analysis_df["ArrivalDelayed15"].mean())
n_total = len(analysis_df)
wilson_low, wilson_high = wilson_interval(analysis_df["ArrivalDelayed15"].sum(), n_total)

day_stats = (
    analysis_df.assign(day=analysis_df["FlightDate"].dt.date)
    .groupby("day")
    .agg(n=("ArrivalDelayed15", "size"), k=("ArrivalDelayed15", "sum"))
)
rng = np.random.default_rng(RANDOM_STATE)
bootstrap_shares = []
n_days = len(day_stats)
day_n = day_stats["n"].to_numpy()
day_k = day_stats["k"].to_numpy()
for _ in range(1000):
    idx = rng.integers(0, n_days, n_days)
    bootstrap_shares.append(day_k[idx].sum() / day_n[idx].sum())
bootstrap_shares = np.array(bootstrap_shares)
bootstrap_low, bootstrap_high = np.quantile(bootstrap_shares, [0.025, 0.975])

uncertainty_table = pd.DataFrame([{
    "estimate_percent": p_hat * 100,
    "n_flights": n_total,
    "wilson_low_percent": wilson_low * 100,
    "wilson_high_percent": wilson_high * 100,
    "bootstrap_low_percent": bootstrap_low * 100,
    "bootstrap_high_percent": bootstrap_high * 100,
    "n_days": n_days,
    "bootstrap_replicates": len(bootstrap_shares),
}])
display(uncertainty_table.round(2))
uncertainty_table.to_csv(REPORTS_DIR / "work_05_variant_uncertainty.csv", index=False)

plt.figure(figsize=(8, 5))
plt.hist(bootstrap_shares * 100, bins=30, color="steelblue", edgecolor="white")
plt.axvline(bootstrap_low * 100, color="red", linestyle="--", label="2,5-й процентиль")
plt.axvline(bootstrap_high * 100, color="red", linestyle="--", label="97,5-й процентиль")
plt.title("Блочный bootstrap доли задержек ≥ 15 мин по дням")
plt.xlabel("Доля рейсов, %")
plt.ylabel("Число повторений")
plt.legend()
save_figure("work_05_variant_bootstrap.png")


# %% [markdown]
# ## Выводы по работе № 5

# %%
w05_summary = pd.Series({
    "Всего запланированных рейсов (all_df)": f"{len(all_df)}",
    "Аналитическая выборка (задержки)": f"{len(analysis_df)}",
    "Исключено, %": f"{(len(all_df) - len(analysis_df)) / len(all_df) * 100:.2f}",
    "Перевозчиков в ранжировании": f"{len(carrier_ranked)}",
    "Аэропортов отправления прошли порог": f"{len(origin_ranked)}",
    "Аэропортов назначения прошли порог": f"{len(destination_ranked)}",
    "Маршрутов прошли порог (50)": f"{len(route_ranked)}",
    "Общая доля отмен, %": f"{status_df['Cancelled'].mean() * 100:.2f}",
    "Общая доля перенаправлений, %": f"{status_df['Diverted'].mean() * 100:.2f}",
    "Доля задержек ≥ 15 мин, %": f"{p_hat * 100:.2f}",
    "Выбранный аэропорт варианта": variant_airport,
})
display(w05_summary.to_frame("Значение"))

# %% [markdown]
# 1. Совокупности для задержек и статусов различны: 68 417 выполненных неперенаправленных рейсов
#    против 70 000 запланированных рейсов; доля отмен (2,02 %) и перенаправлений (0,24 %) считается
#    на всех запланированных рейсах, а доля задержек ≥ 15 мин (22,29 %) — на аналитической выборке.
# 2. По месяцам максимум и средней задержки, и 90-го процентиля приходится на декабрь (16,80 и
#    65 мин); распределение имеет длинный правый хвост (среднее выше медианы), поэтому
#    ранжирование только по среднему недостаточно. Доля задержек ≥ 15 мин максимальна в пятницу
#    (25,2 %), минимальна в субботу (19,7 %).
# 3. По плановому часу отправления доля задержек ≥ 15 мин растёт с 11,3 % в 06:00 до 31,9 % в
#    20:00; ночные часы малочисленны. Это агрегированная картина по местному времени разных
#    аэропортов, она не доказывает причинное влияние времени суток.
# 4. Порог 1000 рейсов прошли 21 аэропорт отправления, 21 аэропорт назначения и 17 перевозчиков.
#    Для направленных маршрутов максимум составляет 137 рейсов, поэтому использован явно указанный
#    учебный порог 50 рейсов: его прошли 197 маршрутов. В топ-20 по доле задержек нет маршрутов с
#    одним перевозчиком (у 9 — два перевозчика, у 11 — три и более), поэтому свойства маршрута и
#    перевозчика в этой выборке разделить трудно.
# 5. Ранги 17 перевозчиков по средней задержке, медиане, 90-му процентилю и доле задержек
#    различаются (ранговая корреляция не равна 1); например, 9E занимает 1-е место по доле
#    задержек ≥ 15 мин (17,88 %) и медиане, но 2-е по средней задержке; US — 1-е по средней
#    задержке и медиане, но 4-е по доле ≥ 15 мин; OH — 17-е по средней задержке (14,00 мин) и
#    по доле (29,16 %). Формулировка «лучший/худший перевозчик» по одному показателю некорректна.
# 6. Прямая стандартизация по общим ячейкам «маршрут — месяц» с порогом 100 рейсов в ячейке
#    не выполняется: максимальный размер любой ячейки «маршрут — месяц — перевозчик» в выборке —
#    15 рейсов, а у пары WN и AA лишь 67 общих ячеек и максимум 4 рейса у обоих. Это ограничение
#    учебной выборки 70 000 строк; результат нельзя подменять стандартизацией при малом охвате.
# 7. Чувствительность к порогу `MIN_GROUP_SIZE` подтверждена: при пороге 100 проходят 102
#    аэропорта отправления и в топ-5 попадает CHS, при 500 — 43 аэропорта, при 1000 — 21
#    аэропорт, при 5000 — ни одного. Списки «самых проблемных» аэропортов различаются, поэтому
#    малые группы не должны включаться в содержательное ранжирование без оговорок.
# 8. Вариант 1: в аэропорту ATL (4 066 рейсов) средняя задержка прибытия 10,49 мин против 8,08
#    мин в целом, а доля задержек ≥ 15 мин — 26,19 % против 22,29 %. У двух крупнейших
#    перевозчиков ATL (DL и EV) вечерний рост доли задержек в целом сохраняется, но профили
#    различаются, а число рейсов в отдельных часах мало́ (например, у EV в 6:00 — 3 рейса).
# 9. Дополнительно: 95%-й интервал Уилсона для общей доли задержек ≥ 15 мин (22,29 %) равен
#    [21,98; 22,61] %, а блочный bootstrap по 366 дням (1 000 повторений) даёт [21,26; 23,32] % —
#    более широкий, поскольку учитывает зависимость рейсов внутри одного дня.
