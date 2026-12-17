# %% [markdown]
# # Компьютерная работа № 3. Контроль качества и логической согласованности данных
#
# **Цель работы** — освоить методы предметно-ориентированного контроля качества авиационных данных,
# выявить недопустимые и противоречивые записи, классифицировать найденные проблемы и сформировать
# журнал качества данных.
#
# **Входные данные** — `data/processed/flights_2008_time_processed.parquet`, результат работы № 2.
#
# **Индивидуальное задание** — вариант 5 «Экстремальные значения» (раздел 7).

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
pd.set_option("display.max_rows", 100)

plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["axes.grid"] = True
plt.rcParams["font.size"] = 11

BASE = Path.cwd()
if not (BASE / "data").is_dir():
    BASE = BASE.parent

PROCESSED_DIR = BASE / "data" / "processed"
REPORTS_DIR = BASE / "reports"
FIGURES_DIR = BASE / "figures"
for directory in (PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR):
    directory.mkdir(parents=True, exist_ok=True)


# %% [markdown]
# ## Шаг 1. Загрузка преобразованных данных

# %%
df = pd.read_parquet(PROCESSED_DIR / "flights_2008_time_processed.parquet")
df["FlightDate"] = pd.to_datetime(df["FlightDate"], errors="coerce")

print("Размер таблицы:", df.shape)
display(df[["FlightDate", "UniqueCarrier", "Origin", "Dest", "CRSDepTime", "ArrDelay"]].head())

# %% [markdown]
# ## Шаг 2. Создание таблицы результатов проверок

# %%
quality_results = []


def register_check(check_name, mask, severity, description, base_mask=None):
    if base_mask is None:
        base_mask = pd.Series(True, index=df.index)
    base_rows = int(base_mask.sum())
    violations = int(mask.sum())
    if base_rows == 0:
        status = "неприменимо (база 0 строк)"
    elif violations > 0:
        status = "применимо: нарушения есть"
    else:
        status = "применимо: выполнено, чисто"
    quality_results.append({
        "check": check_name,
        "severity": severity,
        "base_rows": base_rows,
        "violations": violations,
        "share_percent": float(violations / base_rows * 100) if base_rows else np.nan,
        "status": status,
        "description": description,
    })


# %% [markdown]
# ## Шаг 3. Проверка календарных диапазонов

# %%
invalid_month = df["Month"].notna() & ~df["Month"].between(1, 12)
invalid_day_of_week = df["DayOfWeek"].notna() & ~df["DayOfWeek"].between(1, 7)
invalid_day_of_month = df["DayofMonth"].notna() & ~df["DayofMonth"].between(1, 31)

register_check("invalid_month", invalid_month, "error", "Месяц вне диапазона 1–12",
               base_mask=df["Month"].notna())
register_check("invalid_day_of_week", invalid_day_of_week, "error", "День недели вне диапазона 1–7",
               base_mask=df["DayOfWeek"].notna())
register_check("invalid_day_of_month", invalid_day_of_month, "error", "День месяца вне диапазона 1–31",
               base_mask=df["DayofMonth"].notna())

print("Некорректных календарных значений:", int(
    invalid_month.sum() + invalid_day_of_week.sum() + invalid_day_of_month.sum()))
print("Некорректных дат (FlightDate):", int(df["FlightDate"].isna().sum()))
print("Несоответствий дня недели:", int(df["DayOfWeekMismatch"].sum()))

# %% [markdown]
# Диапазонные проверки записаны как `notna() & ~between(...)`: пропуск в календарном поле не
# трактуется как выход за диапазон (иначе `~between` для NaN дал бы True). Пропуски календарных
# полей контролируются отдельно через `FlightDate.isna()`. В этом наборе пропусков в календарных
# полях нет, поэтому результат не меняется, но запись переносима на наборы с пропусками.

# %% [markdown]
# ## Шаг 4. Проверка бинарных полей

# %%
invalid_cancelled = df["Cancelled"].notna() & ~df["Cancelled"].isin([0, 1])
invalid_diverted = df["Diverted"].notna() & ~df["Diverted"].isin([0, 1])

register_check("invalid_cancelled", invalid_cancelled, "error", "Cancelled должно принимать 0 или 1",
               base_mask=df["Cancelled"].notna())
register_check("invalid_diverted", invalid_diverted, "error", "Diverted должно принимать 0 или 1",
               base_mask=df["Diverted"].notna())

print("Значения Cancelled:", df["Cancelled"].value_counts().to_dict())
print("Значения Diverted:", df["Diverted"].value_counts().to_dict())

# %% [markdown]
# ## Шаг 5. Проверка расстояния и продолжительности

# %%
invalid_distance = df["Distance"].notna() & (df["Distance"] <= 0)
invalid_scheduled_elapsed = df["CRSElapsedTime"].notna() & (df["CRSElapsedTime"] <= 0)
invalid_actual_elapsed = df["ActualElapsedTime"].notna() & (df["ActualElapsedTime"] <= 0)
invalid_air_time = df["AirTime"].notna() & (df["AirTime"] <= 0)
negative_taxi_in = df["TaxiIn"].notna() & (df["TaxiIn"] < 0)
negative_taxi_out = df["TaxiOut"].notna() & (df["TaxiOut"] < 0)

register_check("invalid_distance", invalid_distance, "error", "Расстояние должно быть положительным",
               base_mask=df["Distance"].notna())
register_check("invalid_scheduled_elapsed", invalid_scheduled_elapsed, "error",
               "Плановая продолжительность должна быть положительной",
               base_mask=df["CRSElapsedTime"].notna())
register_check("invalid_actual_elapsed", invalid_actual_elapsed, "error",
               "Фактическая продолжительность должна быть положительной",
               base_mask=df["ActualElapsedTime"].notna())
register_check("invalid_air_time", invalid_air_time, "error",
               "Время в воздухе должно быть положительным для выполненного рейса",
               base_mask=df["AirTime"].notna())
register_check("negative_taxi_in", negative_taxi_in, "error", "TaxiIn не может быть отрицательным",
               base_mask=df["TaxiIn"].notna())
register_check("negative_taxi_out", negative_taxi_out, "error", "TaxiOut не может быть отрицательным",
               base_mask=df["TaxiOut"].notna())

display(df.loc[invalid_scheduled_elapsed,
               ["FlightDate", "UniqueCarrier", "FlightNum", "Origin", "Dest",
                "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "ActualElapsedTime",
                "DepDelay", "ArrDelay"]])

# %% [markdown]
# Обнаружено **одно** нарушение: рейс HA 165 (OGG→HNL, 29.07.2008) имеет `CRSElapsedTime = −140` мин
# при фактической продолжительности 33 мин. Отрицательная плановая продолжительность физически
# невозможна. Задержка прибытия этого рейса (166 мин) рассчитана именно от ошибочной плановой
# продолжительности: `ArrDelay = DepDelay + ActualElapsedTime − CRSElapsedTime = −7 + 33 + 140`.
# Балансовая проверка такого несоответствия **не обнаружит** — арифметика сходится, ошибочно
# исходное значение. Это пример того, почему нужны предметные (диапазонные) проверки, а не только
# балансовые.

# %% [markdown]
# ## Шаг 6. Проверка аэропортов

# %%
same_origin_destination = df["Origin"].notna() & df["Dest"].notna() & (df["Origin"] == df["Dest"])
missing_origin = df["Origin"].isna()
missing_destination = df["Dest"].isna()

register_check("same_origin_destination", same_origin_destination, "warning",
               "Аэропорт отправления совпадает с аэропортом назначения",
               base_mask=df["Origin"].notna() & df["Dest"].notna())
register_check("missing_origin", missing_origin, "error", "Отсутствует аэропорт отправления")
register_check("missing_destination", missing_destination, "error", "Отсутствует аэропорт назначения")

print("Рейсов с Origin == Dest:", int(same_origin_destination.sum()))
print("Пропусков Origin:", int(missing_origin.sum()), " Dest:", int(missing_destination.sum()))
print("Длина кода аэропорта отлична от 3:",
      int((df["Origin"].str.len() != 3).sum() + (df["Dest"].str.len() != 3).sum()))

# %% [markdown]
# ## Шаг 7. Проверка согласованности продолжительности

# %%
df["ElapsedBalance"] = df["ActualElapsedTime"] - (df["TaxiOut"] + df["AirTime"] + df["TaxiIn"])

completed_mask = (df["Cancelled"] == 0) & (df["Diverted"] == 0)

elapsed_balance_violation = (
    completed_mask & df["ElapsedBalance"].notna() & (df["ElapsedBalance"].abs() > 2)
)

register_check("elapsed_balance_violation", elapsed_balance_violation, "warning",
               "Фактическая продолжительность не согласуется с AirTime, TaxiOut и TaxiIn",
               base_mask=completed_mask & df["ElapsedBalance"].notna())

display(df.loc[completed_mask, "ElapsedBalance"].describe(percentiles=[0.01, 0.05, 0.95, 0.99]))

# %%
fig, ax = plt.subplots(figsize=(10, 4.5))
df.loc[completed_mask, "ElapsedBalance"].hist(bins=41, ax=ax, color="steelblue")
ax.set_title("Распределение балансового остатка продолжительности")
ax.set_xlabel("Остаток ActualElapsedTime − (TaxiOut + AirTime + TaxiIn), мин")
ax.set_ylabel("Число рейсов, шт.")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_03_elapsed_balance.png", dpi=150)
plt.show()

# %% [markdown]
# Остаток равен нулю во всех 68 418 выполненных неперенаправленных рейсах: тождество
# `ActualElapsedTime = TaxiOut + AirTime + TaxiIn` выполняется точно. Порог 2 минуты выбран с
# запасом на округление, но фактических нарушений нет даже при нулевом допуске. Это указывает на
# предварительную согласованность набора, а не на высокое качество регистрации в источнике.

# %% [markdown]
# ## Шаг 8. Проверка связи задержек

# %%
df["DelayBalance"] = df["ArrDelay"] - (df["DepDelay"] + df["ActualElapsedTime"] - df["CRSElapsedTime"])

delay_balance_violation = (
    completed_mask & df["DelayBalance"].notna() & (df["DelayBalance"].abs() > 2)
)

register_check("delay_balance_violation", delay_balance_violation, "warning",
               "ArrDelay не согласуется с DepDelay и продолжительностью рейса",
               base_mask=completed_mask & df["DelayBalance"].notna())

display(df.loc[completed_mask, "DelayBalance"].describe(percentiles=[0.01, 0.05, 0.95, 0.99]))

# %%
fig, ax = plt.subplots(figsize=(10, 4.5))
df.loc[completed_mask, "DelayBalance"].hist(bins=41, ax=ax, color="darkorange")
ax.set_title("Распределение балансового остатка задержек")
ax.set_xlabel("Остаток ArrDelay − (DepDelay + ActualElapsedTime − CRSElapsedTime), мин")
ax.set_ylabel("Число рейсов, шт.")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_03_delay_balance.png", dpi=150)
plt.show()

# %% [markdown]
# Знак каждого слагаемого: задержка прибытия равна задержке отправления плюс превышение фактической
# продолжительности над плановой. Если рейс выполнен быстрее расписания, второе слагаемое
# отрицательно и часть задержки отправления компенсируется. Остаток равен нулю во всех строках,
# в том числе в строке с отрицательным `CRSElapsedTime`: формула использует то же ошибочное
# значение, поэтому проверка не выявляет ошибку.

# %% [markdown]
# ## Шаг 9. Создание показателя изменения задержки

# %%
df["DelayChangeDuringFlight"] = df["ArrDelay"] - df["DepDelay"]

display(df["DelayChangeDuringFlight"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]))

# %% [markdown]
# Отрицательное значение — задержка к прибытию уменьшилась, положительное — увеличилась. Это не
# означает, что изменение произошло только в воздухе: в фактическую продолжительность входят
# руление перед взлётом и после посадки.

# %% [markdown]
# ## Шаг 10. Проверка отменённых рейсов

# %%
cancelled_mask = df["Cancelled"] == 1

cancelled_with_arrival_time = cancelled_mask & df["ArrTime"].notna()
cancelled_with_air_time = cancelled_mask & df["AirTime"].notna()
cancelled_without_code = cancelled_mask & df["CancellationCode"].isna()
noncancelled_with_code = (df["Cancelled"] == 0) & df["CancellationCode"].notna()

register_check("cancelled_with_arrival_time", cancelled_with_arrival_time, "warning",
               "У отменённого рейса указано фактическое время прибытия",
               base_mask=cancelled_mask)
register_check("cancelled_with_air_time", cancelled_with_air_time, "warning",
               "У отменённого рейса указано время в воздухе",
               base_mask=cancelled_mask)
register_check("cancelled_without_code", cancelled_without_code, "warning",
               "У отменённого рейса отсутствует код причины",
               base_mask=cancelled_mask)
register_check("noncancelled_with_code", noncancelled_with_code, "warning",
               "Код отмены указан у неотменённого рейса",
               base_mask=(df["Cancelled"] == 0))

print("Отменённых рейсов:", int(cancelled_mask.sum()))
print("Распределение кодов отмены:")
display(df.loc[cancelled_mask, "CancellationCode"].value_counts(dropna=False))

# %% [markdown]
# У всех 1 411 отменённых рейсов отсутствуют `ArrTime`, `ActualElapsedTime` и `AirTime`, и у всех
# указан код причины (A — перевозчик, B — погода, C — система УВД). При этом у 12 рейсов записано
# фактическое время отправления и `DepDelay`, у 5 — `TaxiOut`: отправление состоялось, а рейс
# отменён до взлёта. Ни у одного выполненного рейса код отмены не заполнен.

# %% [markdown]
# ## Шаг 11. Проверка перенаправленных рейсов

# %%
diverted_mask = df["Diverted"] == 1

diverted_with_normal_arrival_delay = diverted_mask & df["ArrDelay"].notna()
cancelled_and_diverted = (df["Cancelled"] == 1) & (df["Diverted"] == 1)

register_check("diverted_with_arrival_delay", diverted_with_normal_arrival_delay, "information",
               "У перенаправленного рейса заполнена ArrDelay",
               base_mask=diverted_mask & df["ArrDelay"].notna())
register_check("cancelled_and_diverted", cancelled_and_diverted, "warning",
               "Рейс одновременно помечен отменённым и перенаправленным",
               base_mask=df["Cancelled"].notna() & df["Diverted"].notna())

print("Перенаправленных рейсов:", int(diverted_mask.sum()))
print("Одновременно отменённых и перенаправленных:", int(cancelled_and_diverted.sum()))
print("Заполненные поля у перенаправленных, %:")
display((df.loc[diverted_mask, ["DepTime", "ArrTime", "ActualElapsedTime",
                                "AirTime", "TaxiIn", "TaxiOut", "ArrDelay"]]
         .notna().mean().mul(100).round(1)).to_frame("% заполнения"))

# %% [markdown]
# У перенаправленных рейсов задержка прибытия и время в воздухе отсутствуют, тогда как руление перед
# взлётом заполнено всегда. Это согласуется с правилами формирования набора: для перенаправленного
# рейса нормальное событие прибытия в плановый аэропорт не наступает. Такие рейсы исключаются из
# анализа задержек, но сохраняются в наборе.

# %% [markdown]
# ## Шаг 12. Проверка причин задержки

# %%
delay_reason_columns = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]

reason_available = df[delay_reason_columns].notna().any(axis=1)
negative_delay_reason = (
    df[delay_reason_columns].notna() & (df[delay_reason_columns] < 0)
).any(axis=1)

register_check("negative_delay_reason", negative_delay_reason, "error",
               "Компонента причины задержки не может быть отрицательной",
               base_mask=reason_available)

df["DelayReasonSum"] = df[delay_reason_columns].sum(axis=1, min_count=1)
df["DelayReasonBalance"] = df["ArrDelay"] - df["DelayReasonSum"]

display(df.loc[reason_available,
               ["ArrDelay", "DelayReasonSum", "DelayReasonBalance"]].describe().round(2))

# %%
reason_coverage = pd.Series({
    "Строк с указанными причинами": int(reason_available.sum()),
    "Доля строк, %": round(reason_available.mean() * 100, 2),
    "Минимальный ArrDelay среди них, мин": df.loc[reason_available, "ArrDelay"].min(),
    "Точных совпадений суммы причин и ArrDelay": int(
        (df.loc[reason_available, "DelayReasonSum"] == df.loc[reason_available, "ArrDelay"]).sum()),
    "Максимальное расхождение, мин": float(df.loc[reason_available, "DelayReasonBalance"].abs().max()),
})
display(reason_coverage.to_frame("Значение"))

# %% [markdown]
# Причины задержки указаны у 15 253 рейсов (21,8 % выборки), и **все** они имеют `ArrDelay ≥ 15` мин.
# Сумма пяти категорий в точности равна задержке прибытия во всех этих строках. Следовательно,
# пропуск в категориях причин — структурный: для рейсов с задержкой менее 15 минут причины не
# публикуются, и трактовать пропуск как нулевую задержку нельзя.

# %% [markdown]
# ## Шаг 13. Проверка полных дубликатов

# %%
full_duplicate_mask = df.duplicated(keep=False)

register_check("full_duplicates", full_duplicate_mask, "warning", "Полностью повторяющиеся строки")
print("Число строк, входящих в полные дубликаты:", int(full_duplicate_mask.sum()))

# %% [markdown]
# ## Шаг 14. Проверка частичных дубликатов

# %%
key_columns = ["Year", "Month", "DayofMonth", "UniqueCarrier",
               "FlightNum", "Origin", "Dest", "CRSDepTime"]

key_duplicate_mask = df.duplicated(subset=key_columns, keep=False)

register_check("possible_key_duplicates", key_duplicate_mask, "warning",
               "Повтор по предполагаемому составному ключу")

print("Строк, повторяющихся по составному ключу:", int(key_duplicate_mask.sum()))
display(df.loc[key_duplicate_mask].sort_values(key_columns).head(20))

# %% [markdown]
# Дубликатов нет ни полных, ни по составному ключу. Автоматическое удаление строк не требуется;
# отсутствие повторов не доказывает единственность ключа в полном наборе, но для данной выборки
# ключ работает.

# %% [markdown]
# ## Шаг 15. Проверка экстремальных значений

# %%
extreme_departure_delay = df["DepDelay"].notna() & (df["DepDelay"].abs() > 24 * 60)
extreme_arrival_delay = df["ArrDelay"].notna() & (df["ArrDelay"].abs() > 24 * 60)
extreme_taxi_out = df["TaxiOut"].notna() & (df["TaxiOut"] > 180)

register_check("extreme_departure_delay", extreme_departure_delay, "warning",
               "Модуль задержки отправления превышает 24 часа",
               base_mask=df["DepDelay"].notna())
register_check("extreme_arrival_delay", extreme_arrival_delay, "warning",
               "Модуль задержки прибытия превышает 24 часа",
               base_mask=df["ArrDelay"].notna())
register_check("extreme_taxi_out", extreme_taxi_out, "warning",
               "Время TaxiOut превышает 180 минут",
               base_mask=df["TaxiOut"].notna())

print("Максимальная задержка отправления, мин:", df["DepDelay"].max())
print("Максимальная задержка прибытия, мин:", df["ArrDelay"].max())
print("Максимальное руление перед взлётом, мин:", df["TaxiOut"].max())

# %% [markdown]
# Задержек более 24 часов нет: максимум 1146 мин (19 ч 6 мин) по отправлению и 1148 мин по
# прибытию. Порог 24 часа здесь не срабатывает, но он предметно обоснован: задержка больше суток
# означала бы, что рейс относится к другим суткам, и требовала бы проверки календарной даты.
# `TaxiOut > 180` мин выявлено у 11 рейсов (0,02 %) — такие значения возможны при закрытии
# аэродрома или длинной очереди на вылет, поэтому они помечаются, но не удаляются.

# %% [markdown]
# ## Шаг 16. Формирование итоговой таблицы качества

# %%
quality_table = pd.DataFrame(quality_results).sort_values(
    ["severity", "violations"], ascending=[True, False]
)
quality_table["severity"] = pd.Categorical(
    quality_table["severity"], categories=["error", "warning", "information"], ordered=True
)
quality_table = quality_table.sort_values(["severity", "violations"], ascending=[True, False])
quality_table["severity"] = quality_table["severity"].astype(str)

display(quality_table)
quality_table.to_csv(REPORTS_DIR / "work_03_quality_checks.csv", index=False)

print("Всего проверок:", len(quality_table))
print("Проверок с нарушениями:", int((quality_table["status"] == "применимо: нарушения есть").sum()))
print("Выполнено без нарушений:",
      int((quality_table["status"] == "применимо: выполнено, чисто").sum()))
print("Неприменимо (база 0 строк):",
      int(quality_table["status"].str.startswith("неприменимо").sum()))

# %% [markdown]
# ## Шаг 17. Формирование флагов качества строки

# %%
df["HasCriticalError"] = (
    invalid_month
    | invalid_day_of_week
    | invalid_day_of_month
    | invalid_cancelled
    | invalid_diverted
    | invalid_distance
    | invalid_scheduled_elapsed
    | invalid_actual_elapsed
    | invalid_air_time
    | negative_taxi_in
    | negative_taxi_out
    | missing_origin
    | missing_destination
    | negative_delay_reason
)

df["HasQualityWarning"] = (
    same_origin_destination
    | elapsed_balance_violation
    | delay_balance_violation
    | cancelled_with_arrival_time
    | cancelled_with_air_time
    | cancelled_without_code
    | noncancelled_with_code
    | cancelled_and_diverted
    | full_duplicate_mask
    | key_duplicate_mask
    | extreme_departure_delay
    | extreme_arrival_delay
    | extreme_taxi_out
)

print("Строк с критической ошибкой:", int(df["HasCriticalError"].sum()))
print("Строк с предупреждением:", int(df["HasQualityWarning"].sum()))

# %% [markdown]
# В перечень критических ошибок добавлены `invalid_actual_elapsed` и `invalid_air_time`: в тексте
# методических указаний (шаг 17) они зарегистрированы как `error`, но в итоговый флаг не включены.
# Без этого строки с нулевой фактической продолжительностью попали бы в аналитическую выборку.

# %% [markdown]
# ## Шаг 18. Создание аналитической выборки

# %%
analysis_df = df.loc[
    (df["Cancelled"] == 0)
    & (df["Diverted"] == 0)
    & df["ArrDelay"].notna()
    & df["DepDelay"].notna()
    & ~df["HasCriticalError"]
].copy()

print("Размер аналитической выборки:", analysis_df.shape)

# %%
exclusion_table = pd.Series({
    "Исходный набор": len(df),
    "Отменённые рейсы": int((df["Cancelled"] == 1).sum()),
    "Перенаправленные рейсы": int(((df["Cancelled"] == 0) & (df["Diverted"] == 1)).sum()),
    "Пропуск ArrDelay у выполненных": int(((df["Cancelled"] == 0) & (df["Diverted"] == 0)
                                           & df["ArrDelay"].isna()).sum()),
    "Пропуск DepDelay у выполненных": int(((df["Cancelled"] == 0) & (df["Diverted"] == 0)
                                           & df["ArrDelay"].notna() & df["DepDelay"].isna()).sum()),
    "Критические ошибки (после статусных фильтров)": int(
        ((df["Cancelled"] == 0) & (df["Diverted"] == 0) & df["ArrDelay"].notna()
         & df["DepDelay"].notna() & df["HasCriticalError"]).sum()),
    "Аналитическая выборка": len(analysis_df),
})
display(exclusion_table.to_frame("Строк"))

# %% [markdown]
# ## Шаг 19. Сохранение результатов

# %%
df.to_parquet(PROCESSED_DIR / "flights_2008_quality_checked.parquet", index=False)
analysis_df.to_parquet(PROCESSED_DIR / "flights_2008_analysis_sample.parquet", index=False)

print("Сохранено:", (PROCESSED_DIR / "flights_2008_quality_checked.parquet").name, df.shape)
print("Сохранено:", (PROCESSED_DIR / "flights_2008_analysis_sample.parquet").name, analysis_df.shape)

# %% [markdown]
# ## 6. Журнал обработки

# %%
journal = pd.DataFrame([
    {"Этап": 1, "Проверка или преобразование": "Некорректная календарная дата",
     "Число затронутых строк": int(df["FlightDate"].isna().sum()),
     "Принятое решение": "Исключить из аналитической выборки",
     "Обоснование": "Невозможно определить дату"},
    {"Этап": 2, "Проверка или преобразование": "Отрицательная плановая продолжительность",
     "Число затронутых строк": int(invalid_scheduled_elapsed.sum()),
     "Принятое решение": "Пометить как критическую ошибку, исключить",
     "Обоснование": "Физически невозможно; искажает ArrDelay"},
    {"Этап": 3, "Проверка или преобразование": "Отменённый рейс без времени прибытия",
     "Число затронутых строк": int(cancelled_mask.sum()),
     "Принятое решение": "Сохранить, исключить из анализа задержек",
     "Обоснование": "Структурный пропуск"},
    {"Этап": 4, "Проверка или преобразование": "Перенаправленный рейс без ArrDelay",
     "Число затронутых строк": int(diverted_mask.sum()),
     "Принятое решение": "Сохранить, исключить из анализа задержек",
     "Обоснование": "Нет нормального события прибытия"},
    {"Этап": 5, "Проверка или преобразование": "Пропуск категорий причин задержки",
     "Число затронутых строк": int((~reason_available).sum()),
     "Принятое решение": "Сохранить, не заменять нулями",
     "Обоснование": "Причины публикуются только при ArrDelay ≥ 15"},
    {"Этап": 6, "Проверка или преобразование": "TaxiOut более 180 минут",
     "Число затронутых строк": int(extreme_taxi_out.sum()),
     "Принятое решение": "Пометить предупреждением, не удалять",
     "Обоснование": "Возможное редкое эксплуатационное событие"},
    {"Этап": 7, "Проверка или преобразование": "Полные и ключевые дубликаты",
     "Число затронутых строк": int(full_duplicate_mask.sum() + key_duplicate_mask.sum()),
     "Принятое решение": "Не требуется",
     "Обоснование": "Дубликатов не обнаружено"},
    {"Этап": 8, "Проверка или преобразование": "Балансовые тождества продолжительности и задержек",
     "Число затронутых строк": int(elapsed_balance_violation.sum() + delay_balance_violation.sum()),
     "Принятое решение": "Не требуется",
     "Обоснование": "Тождества выполняются точно; но они не выявляют ошибку CRSElapsedTime"},
])
display(journal)
journal.to_csv(REPORTS_DIR / "work_03_journal.csv", index=False)

# %% [markdown]
# ## 7. Индивидуальное задание. Вариант 5. Экстремальные значения
#
# Показатель — `ArrDelay`. Способы выявления:
#
# 1. предметный порог значительной задержки `ArrDelay ≥ 180` мин;
# 2. верхняя граница IQR: `ArrDelay > Q3 + 1.5·IQR`;
# 3. нижняя граница IQR: `ArrDelay < Q1 − 1.5·IQR` (для полноты двустороннего правила);
# 4. порог по процентилю: `ArrDelay > 99-й процентиль`.

# %%
delay = analysis_df["ArrDelay"]

q1, q3 = delay.quantile(0.25), delay.quantile(0.75)
iqr = q3 - q1
lower_iqr = q1 - 1.5 * iqr
upper_iqr = q3 + 1.5 * iqr
upper_p99 = delay.quantile(0.99)

mask_subject = analysis_df["ArrDelay"] >= 180
mask_iqr = analysis_df["ArrDelay"] > upper_iqr
mask_iqr_lower = analysis_df["ArrDelay"] < lower_iqr
mask_p99 = analysis_df["ArrDelay"] > upper_p99

methods = pd.DataFrame([
    {"Способ": "Предметный порог 180 мин", "Порог": 180.0,
     "Число рейсов": int(mask_subject.sum()),
     "Доля, %": round(mask_subject.mean() * 100, 2)},
    {"Способ": "Верхняя граница IQR (Q3 + 1,5·IQR)", "Порог": round(upper_iqr, 1),
     "Число рейсов": int(mask_iqr.sum()),
     "Доля, %": round(mask_iqr.mean() * 100, 2)},
    {"Способ": "Нижняя граница IQR (Q1 − 1,5·IQR)", "Порог": round(lower_iqr, 1),
     "Число рейсов": int(mask_iqr_lower.sum()),
     "Доля, %": round(mask_iqr_lower.mean() * 100, 2)},
    {"Способ": "99-й процентиль", "Порог": round(upper_p99, 1),
     "Число рейсов": int(mask_p99.sum()),
     "Доля, %": round(mask_p99.mean() * 100, 2)},
])
print(f"Q1 = {q1:.1f}, Q3 = {q3:.1f}, IQR = {iqr:.1f}, "
      f"нижняя граница IQR = {lower_iqr:.1f}, верхняя граница IQR = {upper_iqr:.1f}")
display(methods)

# %%
overlap = pd.Series({
    "Верхних IQR-выбросов (выше 45 мин)": int(mask_iqr.sum()),
    "Нижних IQR-выбросов (ниже −43 мин)": int(mask_iqr_lower.sum()),
    "Всего по двустороннему правилу IQR": int((mask_iqr | mask_iqr_lower).sum()),
    "Верхние IQR-выбросы, не являющиеся значительной задержкой": int((mask_iqr & ~mask_subject).sum()),
    "Значительные задержки, не попавшие в верхние IQR-выбросы": int((mask_subject & ~mask_iqr).sum()),
    "Максимальная ArrDelay среди IQR-выбросов, мин": float(analysis_df.loc[mask_iqr, "ArrDelay"].max()),
})
display(overlap.to_frame("Значение"))

# %%
top_extreme = (
    analysis_df.loc[mask_iqr]
      .sort_values("ArrDelay", ascending=False)
      [["FlightDate", "UniqueCarrier", "FlightNum", "Origin", "Dest", "DepDelay", "ArrDelay",
        "ActualElapsedTime", "CRSElapsedTime", "DelayChangeDuringFlight", "CarrierDelay"]]
)
display(top_extreme.head(15))

# %%
print("Доля верхних IQR-выбросов с заполненными причинами задержки, %:",
      round(analysis_df.loc[mask_iqr, "DelayReasonSum"].notna().mean() * 100, 1))

# %%
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.hist(analysis_df["ArrDelay"].clip(upper=400), bins=80, color="steelblue")
ax.axvline(180, color="red", linestyle="--", label="предметный порог 180 мин")
ax.axvline(upper_iqr, color="black", linestyle=":", label=f"граница IQR {upper_iqr:.0f} мин")
ax.set_title("Задержка прибытия: предметный и статистический пороги")
ax.set_xlabel("Задержка прибытия, мин (значения обрезаны на 400 мин)")
ax.set_ylabel("Число рейсов, шт.")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_03_extreme_thresholds.png", dpi=150)
plt.show()

# %% [markdown]
# Сравнение способов. Предметный порог 180 мин выделяет 0,84 % рейсов (575 строк) — это событие,
# значимое для пассажира и для расписания. Верхняя граница IQR даёт порог 45 мин и формально
# объявляет выбросами 6 198 рейсов (9,06 %), то есть каждого одиннадцатого; нижняя граница (−43 мин)
# добавляет ещё 62 рейса (0,09 %), двустороннее правило — 6 260 рейсов (9,15 %). Медиана верхних
# «выбросов» — 79 мин, и 90,7 % из них не дотягивают до 180 мин. Статистический критерий при таком
# распределении почти бесполезен как индикатор аномалии: он измеряет удалённость от медианы, а не
# необычность события. Поэтому автоматически удалять IQR-выбросы нельзя — среди них преобладают
# обычные задержки в 50–120 минут.
#
# Значительные задержки (≥ 180 мин) в подавляющем большинстве объяснены категориями причин, то есть
# подтверждены источником. Удалению не подлежат ни те, ни другие: удаление допустимо только при
# доказанной ошибке регистрации, а единственная такая строка в наборе (HA 165 с отрицательной
# плановой продолжительностью) уже исключена как критическая ошибка.

# %% [markdown]
# ## Выводы по работе № 3

# %%
w03_summary = pd.Series({
    "Всего проверок": f"{len(quality_table)}",
    "Проверок с нарушениями": f"{int((quality_table['status'] == 'применимо: нарушения есть').sum())}",
    "Выполнено без нарушений": f"{int((quality_table['status'] == 'применимо: выполнено, чисто').sum())}",
    "Неприменимо (база 0 строк)": f"{int(quality_table['status'].str.startswith('неприменимо').sum())}",
    "Критических ошибок, строк": f"{int(df['HasCriticalError'].sum())}",
    "Предупреждений, строк": f"{int(df['HasQualityWarning'].sum())}",
    "Аналитическая выборка": f"{len(analysis_df)}",
    "Доля от исходного набора, %": f"{len(analysis_df) / len(df) * 100:.2f}",
    "Верхняя граница IQR (выше 45 мин)": f"{int(mask_iqr.sum())}",
    "Двустороннее правило IQR": f"{int((mask_iqr | mask_iqr_lower).sum())}",
    "Значительных задержек (≥ 180 мин)": f"{int(mask_subject.sum())}",
})
display(w03_summary.to_frame("Значение"))

# %% [markdown]
# 1. Выполнено 28 проверок: 2 с нарушениями (отрицательная плановая продолжительность — 1 строка;
#    `TaxiOut > 180` мин — 11 строк), 25 выполнено без нарушений и 1 проверка
#    (`diverted_with_arrival_delay`) неприменима: в данных нет перенаправленных рейсов с
#    заполненным `ArrDelay` (база 0 строк).
# 2. Пропуски в наборе структурные: они объясняются статусом рейса и правилами публикации причин
#    задержки, а не дефектами регистрации.
# 3. Балансовые тождества продолжительности и задержек выполняются точно во всех 68 418
#    выполненных рейсах, поэтому эти проверки не выявили ни одной ошибки.
# 4. Единственная реальная ошибка — `CRSElapsedTime = −140` у HA 165 (OGG→HNL): балансы её не
#    ловят, потому что она входит в оба тождества; обнаруживает её только диапазонная проверка.
# 5. Дубликатов нет ни полных, ни по составному ключу; правило автоматического удаления не нужно.
# 6. Флаг критической ошибки дополнен проверками фактической продолжительности и времени в воздухе,
#    которые в методике зарегистрированы как `error`, но не входили в итоговый флаг.
# 7. Aналитическая выборка — 68 417 рейсов: выполненные, неперенаправленные, с известными
#    задержками и без критических ошибок.
# 8. Верхняя граница IQR (45 мин) выделяет 6 198 рейсов (9,06 %) — каждого одиннадцатого;
#    нижняя граница (−43 мин) добавляет ещё 62 рейса (0,09 %), двустороннее правило — 6 260 (9,15 %).
#    Для поиска аномалий критерий непригоден; предметный порог 180 мин (575 рейсов, 0,84 %)
#    содержательнее.
# 9. Экстремальные значения помечаются, но не удаляются: большая задержка — эксплуатационное
#    событие, а не ошибка данных.
# 10. Ограничение: набор предварительно согласован (нулевые балансы, отсутствие дубликатов),
#     поэтому полученные оценки качества характеризуют выборку, а не исходную систему регистрации.
