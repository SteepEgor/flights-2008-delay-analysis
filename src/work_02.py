# %% [markdown]
# # Компьютерная работа № 2. Преобразование календарных данных и времени
#
# **Цель работы** — освоить корректное преобразование календарных полей и времени авиационных
# событий в формате `HHMM`, сформировать производные временные признаки и исследовать переход
# через полночь.
#
# **Индивидуальное задание** — вариант 3 «Переход через полночь» (раздел 6).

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
pd.set_option("display.width", 160)
pd.set_option("display.max_rows", 100)

plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["axes.grid"] = True
plt.rcParams["font.size"] = 11

BASE = Path.cwd()
if not (BASE / "data").is_dir():
    BASE = BASE.parent

DATA_PATH = BASE / "data" / "flights_2008.csv"
PROCESSED_DIR = BASE / "data" / "processed"
REPORTS_DIR = BASE / "reports"
FIGURES_DIR = BASE / "figures"
for directory in (PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR):
    directory.mkdir(parents=True, exist_ok=True)


# %% [markdown]
# ## Шаг 1. Загрузка исходного файла
#
# Работа выполняется над исходным файлом: производные признаки работы № 1 (`Route`, `AirportPair`)
# не сохранялись, поэтому набор формируется заново от исходных данных.

# %%
df = pd.read_csv(DATA_PATH, low_memory=False)
print("Размер таблицы:", df.shape)

# %% [markdown]
# ## Шаг 2. Формирование календарной даты

# %%
df["FlightDate"] = pd.to_datetime(
    {
        "year": pd.to_numeric(df["Year"], errors="coerce"),
        "month": pd.to_numeric(df["Month"], errors="coerce"),
        "day": pd.to_numeric(df["DayofMonth"], errors="coerce"),
    },
    errors="coerce",
)

display(df[["Year", "Month", "DayofMonth", "FlightDate"]].head())

invalid_date_count = df["FlightDate"].isna().sum()
print("Число некорректных дат:", invalid_date_count)
print("Диапазон дат:", df["FlightDate"].min().date(), "—", df["FlightDate"].max().date())
print("Различных календарных дат:", df["FlightDate"].nunique())

# %% [markdown]
# Некорректных дат нет: все сочетания год–месяц–день существуют в календаре 2008 года, включая
# 29 февраля (2008 год — високосный), и покрывают все 366 дней периода.

# %% [markdown]
# ## Шаг 3. Проверка дня недели

# %%
df["CalculatedDayOfWeek"] = df["FlightDate"].dt.day_of_week + 1
df["DayOfWeekMismatch"] = df["CalculatedDayOfWeek"] != df["DayOfWeek"]

mismatch_count = df["DayOfWeekMismatch"].sum()
print("Число несоответствий дня недели:", mismatch_count)

display(
    df.loc[
        df["DayOfWeekMismatch"],
        ["Year", "Month", "DayofMonth", "DayOfWeek", "CalculatedDayOfWeek", "FlightDate"],
    ].head(20)
)

display(pd.crosstab(df["DayOfWeek"], df["CalculatedDayOfWeek"]))

# %% [markdown]
# Расхождений нет: поле `DayOfWeek` согласовано с календарной датой по схеме 1 — понедельник,
# 7 — воскресенье. Это подтверждает правильность выбранного смещения (`dt.day_of_week + 1`).

# %% [markdown]
# ## Шаг 4. Разработка функции проверки HHMM

# %%
def validate_hhmm(series):
    values = pd.to_numeric(series, errors="coerce")
    is_integer = values.isna() | np.isclose(values, np.round(values))
    integer_values = values.round()
    hours = integer_values // 100
    minutes = integer_values % 100
    standard_time = hours.between(0, 23) & minutes.between(0, 59)
    midnight_2400 = (hours == 24) & (minutes == 0)
    return values.isna() | (is_integer & (standard_time | midnight_2400))


time_columns = ["CRSDepTime", "CRSArrTime", "DepTime", "ArrTime"]

time_validation_results = []
for column in time_columns:
    valid_mask = validate_hhmm(df[column])
    time_validation_results.append({
        "column": column,
        "missing": int(df[column].isna().sum()),
        "invalid": int((~valid_mask).sum()),
        "value_2400": int((df[column] == 2400).sum()),
    })

time_validation_table = pd.DataFrame(time_validation_results)
display(time_validation_table)

# %% [markdown]
# ## Шаг 5. Просмотр недопустимых значений

# %%
for column in time_columns:
    valid_mask = validate_hhmm(df[column])
    invalid_values = df.loc[~valid_mask, column].value_counts(dropna=False).head(20)
    print(f"\nНедопустимые значения в {column}:")
    display(invalid_values)

# %% [markdown]
# Недопустимых значений нет ни в одном из четырёх полей: все минуты лежат в диапазоне 00–59, все
# часы — в 00–24, значение `2400` встречается только в поле минут 00. Дробных значений времени тоже
# нет, хотя поля загружены как `float64` (это следствие пропусков, а не дробных времён).
# Значение `2400` присутствует: 29 раз в `ArrTime`, 5 раз в `CRSArrTime`, 3 раза в `DepTime`.

# %% [markdown]
# ## Шаг 6. Преобразование HHMM в минуты от начала суток

# %%
def hhmm_to_minutes(series):
    values = pd.to_numeric(series, errors="coerce")
    integer_values = values.round()
    hours = integer_values // 100
    minutes = integer_values % 100

    valid_standard = hours.between(0, 23) & minutes.between(0, 59)
    valid_2400 = (hours == 24) & (minutes == 0)

    result = pd.Series(np.nan, index=series.index, dtype="float64")
    result.loc[valid_standard] = hours.loc[valid_standard] * 60 + minutes.loc[valid_standard]
    result.loc[valid_2400] = 0
    return result


def hhmm_day_shift(series):
    values = pd.to_numeric(series, errors="coerce")
    return (values == 2400).astype("int8")


for column in time_columns:
    df[column + "_Minutes"] = hhmm_to_minutes(df[column])
    df[column + "_DayShift"] = hhmm_day_shift(df[column])

display(
    df[["CRSDepTime", "CRSDepTime_Minutes", "CRSDepTime_DayShift"]].head(20)
)

# %%
check_2400 = df.loc[df["ArrTime"] == 2400, ["ArrTime", "ArrTime_Minutes", "ArrTime_DayShift"]]
print("Строки со значением 2400 в ArrTime (первые 10):")
display(check_2400.head(10))
print("Все минуты для 2400 равны нулю:", bool((check_2400["ArrTime_Minutes"] == 0).all()))

# %% [markdown]
# Значение `2400` преобразовано в 0 минут со сдвигом даты на одни сутки (`DayShift = 1`), как требует
# п. 4.1. Без сдвига такое время превратилось бы в некорректное «24:00» и исказило бы сортировку.

# %% [markdown]
# ## Шаг 7. Создание плановой временной метки отправления

# %%
df["ScheduledDepartureDateTime"] = (
    df["FlightDate"]
    + pd.to_timedelta(df["CRSDepTime_DayShift"], unit="D")
    + pd.to_timedelta(df["CRSDepTime_Minutes"], unit="m")
)

display(df[["FlightDate", "CRSDepTime", "ScheduledDepartureDateTime"]].head())

# %% [markdown]
# Метка выражена в **локальном времени аэропорта отправления**. Между аэропортами разных часовых
# поясов она не сопоставима напрямую.

# %% [markdown]
# ## Шаг 8. Создание расчётной плановой временной метки прибытия

# %%
df["ScheduledArrivalDateTimeCalculated"] = (
    df["ScheduledDepartureDateTime"]
    + pd.to_timedelta(df["CRSElapsedTime"], unit="m")
)

display(
    df[
        ["CRSDepTime", "CRSArrTime", "CRSElapsedTime",
         "ScheduledDepartureDateTime", "ScheduledArrivalDateTimeCalculated"]
    ].head(10)
)

# %% [markdown]
# Расчётная метка построена на условной шкале аэропорта отправления: она прибавляет плановую
# продолжительность, а не переводит часы в часовой пояс пункта назначения. Поэтому она не обязана
# совпадать с `CRSArrTime` — различие и есть сдвиг часовых поясов. Именно эта метка позже позволяет
# корректно определить, относится ли прибытие к следующим суткам.

# %% [markdown]
# ## Шаг 9. Выделение часа и части суток

# %%
df["ScheduledDepartureHour"] = (df["CRSDepTime_Minutes"] // 60).astype("Int64")


def get_day_period(hour):
    if pd.isna(hour):
        return pd.NA
    if 0 <= hour < 6:
        return "Ночь"
    if 6 <= hour < 12:
        return "Утро"
    if 12 <= hour < 18:
        return "День"
    return "Вечер"


df["ScheduledDeparturePeriod"] = (
    df["ScheduledDepartureHour"].apply(get_day_period).astype("category")
)

display(df["ScheduledDeparturePeriod"].value_counts(dropna=False))
print("Границы частей суток: ночь 00:00–05:59, утро 06:00–11:59, "
      "день 12:00–17:59, вечер 18:00–23:59.")

# %% [markdown]
# Границы заданы исследователем и не являются универсальными. Они выбраны так, чтобы разделить
# ночные рейсы, утренний пик, дневной спад и вечерний пик.

# %% [markdown]
# ## Шаг 10. Формирование признака выходного дня

# %%
df["IsWeekend"] = df["DayOfWeek"].isin([6, 7])

display(pd.crosstab(df["DayOfWeek"], df["IsWeekend"]))

# %% [markdown]
# ## Шаг 11. Формирование циклических признаков

# %%
departure_hour_fractional = df["CRSDepTime_Minutes"] / 60

df["DepartureHourSin"] = np.sin(2 * np.pi * departure_hour_fractional / 24)
df["DepartureHourCos"] = np.cos(2 * np.pi * departure_hour_fractional / 24)
df["DayOfWeekSin"] = np.sin(2 * np.pi * (df["DayOfWeek"] - 1) / 7)
df["DayOfWeekCos"] = np.cos(2 * np.pi * (df["DayOfWeek"] - 1) / 7)

cyclical_columns = ["DepartureHourSin", "DepartureHourCos", "DayOfWeekSin", "DayOfWeekCos"]
display(df[cyclical_columns].describe().round(4))

# %%
print("Все значения в пределах [−1; 1]:",
      bool(((df[cyclical_columns].abs() <= 1 + 1e-12).all()).all()))

hour_check = pd.DataFrame({
    "hour": [0, 6, 12, 18, 23],
}).assign(
    sin=lambda d: np.sin(2 * np.pi * d["hour"] / 24).round(3),
    cos=lambda d: np.cos(2 * np.pi * d["hour"] / 24).round(3),
)
display(hour_check)

# %% [markdown]
# Циклическое кодирование переводит час и день недели на окружность: 23:00 и 00:00 оказываются
# рядом (синусы −0,259 и 0), тогда как в обычной шкале они различаются на 23 единицы. Кодирование
# нужно для моделей, чувствительных к расстоянию между значениями; для описательной статистики
# оно не применяется.

# %%
cyclic_hour_table = pd.DataFrame({"hour": range(24)})
cyclic_hour_table["sin"] = np.sin(2 * np.pi * cyclic_hour_table["hour"] / 24)
cyclic_hour_table["cos"] = np.cos(2 * np.pi * cyclic_hour_table["hour"] / 24)

cyclic_sample = df.sample(n=min(10_000, len(df)), random_state=42)
circle = np.linspace(0, 2 * np.pi, 361)

fig, ax = plt.subplots(figsize=(7, 7))
ax.plot(np.cos(circle), np.sin(circle), color="gray", linestyle="--", linewidth=1)
ax.scatter(
    cyclic_sample["DepartureHourCos"],
    cyclic_sample["DepartureHourSin"],
    s=6, alpha=0.06, color="steelblue",
    label="Рейсы (случайная выборка 10 000)",
)
for h in [0, 6, 12, 18, 23]:
    angle = 2 * np.pi * h / 24
    ax.scatter([np.cos(angle)], [np.sin(angle)], s=60, color="darkorange", zorder=3)
    ax.annotate(
        f"{h:02d}:00", (np.cos(angle), np.sin(angle)),
        textcoords="offset points", xytext=(8, 6), fontsize=10,
    )
ax.set_aspect("equal")
ax.set_xlim(-1.3, 1.3)
ax.set_ylim(-1.3, 1.3)
ax.set_title("Циклическое представление часа отправления")
ax.set_xlabel("DepartureHourCos")
ax.set_ylabel("DepartureHourSin")
ax.legend(loc="lower left", fontsize=9)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_02_cyclic_hour.png", dpi=150)
plt.show()

distance_23_0 = float(np.hypot(
    cyclic_hour_table.loc[23, "cos"] - cyclic_hour_table.loc[0, "cos"],
    cyclic_hour_table.loc[23, "sin"] - cyclic_hour_table.loc[0, "sin"],
))
print("Евклидово расстояние между 23:00 и 00:00 на окружности:",
      round(distance_23_0, 3))

# %% [markdown]
# На диаграмме часы 0, 6, 12 и 18 образуют четверти окружности, а 23:00 и 00:00 расположены рядом:
# расстояние между ними на окружности 0,26, тогда как в обычной линейной шкале — 23 единицы.
# Поэтому для моделей, чувствительных к расстоянию между значениями, час следует кодировать
# парой синуса и косинуса; для описательной статистики достаточно исходного часа.

# %% [markdown]
# ## Шаг 12. Восстановление фактического времени отправления

# %%
df["ActualDepartureDateTimeCalculated"] = (
    df["ScheduledDepartureDateTime"] + pd.to_timedelta(df["DepDelay"], unit="m")
)

calculated_actual_dep_minutes = (
    df["ActualDepartureDateTimeCalculated"].dt.hour * 60
    + df["ActualDepartureDateTimeCalculated"].dt.minute
)

difference = (calculated_actual_dep_minutes - df["DepTime_Minutes"]).abs()
df["DepTimeDifferenceModuloDay"] = np.minimum(difference, 1440 - difference)

expected_dep_defined = df["ActualDepartureDateTimeCalculated"].notna()
actual_dep_defined = df["DepTime_Minutes"].notna()
comparison_base_mask = expected_dep_defined & actual_dep_defined
comparison_base = df.loc[comparison_base_mask, "DepTimeDifferenceModuloDay"]

print("Всего строк:", len(df))
print("Метка не построена (нет DepDelay):", int((~expected_dep_defined).sum()))
print("Нет фактического времени DepTime:", int((~actual_dep_defined).sum()))
print("Строк вне сравнения:", int((~comparison_base_mask).sum()))
print("База сравнения, строк:", int(comparison_base_mask.sum()))
display(comparison_base.describe())
print("Расхождений более 1 минуты на базе сравнения:",
      int((comparison_base > 1).sum()),
      f"({(comparison_base > 1).mean() * 100:.3f}%)")

dep_2400_check = df.loc[
    df["DepTime"] == 2400,
    ["FlightDate", "UniqueCarrier", "FlightNum", "CRSDepTime", "DepDelay",
     "DepTime", "DepTime_Minutes", "DepTime_DayShift",
     "ActualDepartureDateTimeCalculated", "DepTimeDifferenceModuloDay"],
]
display(dep_2400_check)
print("Строк с DepTime = 2400:", len(dep_2400_check))
print("Из них DepTime_Minutes = 0 и сдвиг суток = 1:",
      int(((dep_2400_check["DepTime_Minutes"] == 0)
           & (dep_2400_check["DepTime_DayShift"] == 1)).sum()))
print("Расхождение по модулю суток равно нулю:",
      int((dep_2400_check["DepTimeDifferenceModuloDay"] == 0).sum()))

# %% [markdown]
# Проверка выполнена на явной базе: 68 601 строка, где одновременно есть `DepDelay` и `DepTime`.
# Строки без фактического отправления (1 399 отменённых) исключены из базы и посчитаны отдельно,
# а не замаскированы под нулевое расхождение. На этой базе расхождение по модулю суток равно нулю
# во всех строках. Для трёх строк со значением `DepTime = 2400` преобразование даёт 0 минут и
# сдвиг суток, а расчётная метка через `DepDelay` корректно приходится на 00:00 следующих суток.
# Это подтверждает согласованность `DepDelay` и `DepTime`; восстановление через задержку корректнее
# прямого объединения даты с `DepTime`, так как учитывает отправление после полуночи.

# %% [markdown]
# ## Шаг 13. Формирование маршрута и сортировка

# %%
df["Route"] = df["Origin"].astype("string") + "-" + df["Dest"].astype("string")

df = df.sort_values(
    ["ScheduledDepartureDateTime", "UniqueCarrier", "FlightNum"]
).reset_index(drop=True)

print("Размер таблицы после преобразований:", df.shape)
print("Созданные признаки:")
created = [c for c in df.columns if c not in pd.read_csv(DATA_PATH, nrows=0).columns]
print(len(created), "—", ", ".join(created))

# %% [markdown]
# ## Шаг 14. Сохранение результата

# %%
output_csv = PROCESSED_DIR / "flights_2008_time_processed.csv"
df.to_csv(output_csv, index=False)

output_parquet = PROCESSED_DIR / "flights_2008_time_processed.parquet"
df.to_parquet(output_parquet, index=False)

print("Сохранено:", output_csv.name, f"({output_csv.stat().st_size / 1024**2:.1f} Мбайт)")
print("Сохранено:", output_parquet.name, f"({output_parquet.stat().st_size / 1024**2:.1f} Мбайт)")

# %% [markdown]
# ## 6. Индивидуальное задание. Вариант 3. Переход через полночь

# %%
late_departures = df.loc[df["CRSDepTime_Minutes"] >= 21 * 60].copy()
print("Рейсов с плановым отправлением с 21:00:", len(late_departures),
      f"({len(late_departures) / len(df) * 100:.2f}% выборки)")

next_day_arrival = (
    df["ScheduledArrivalDateTimeCalculated"].dt.normalize()
    > df["ScheduledDepartureDateTime"].dt.normalize()
)
print("Рейсов, расчётное прибытие которых относится к следующим суткам:",
      int(next_day_arrival.sum()), f"({next_day_arrival.mean() * 100:.2f}%)")

# %%
crossing_hours = (
    df.loc[next_day_arrival, "ScheduledDepartureHour"]
      .value_counts()
      .sort_index()
      .rename("flights")
      .to_frame()
)
crossing_hours.index.name = "Плановый час отправления"
display(crossing_hours.T)

# %% [markdown]
# Основная часть таких рейсов (89,6 %) отправляется с 19:00 до 23:59 — это ожидаемо. Но есть и
# дневные отправления (13:00–18:59, 182 рейса): это дальнемагистральные маршруты с плановой
# продолжительностью до 11 часов. Поэтому нельзя считать переход через полночь свойством только
# вечерних рейсов: признак нужно строить по расчётной метке прибытия, а не по часу отправления.
# Для всех таких рейсов вычитание `CRSArrTime − CRSDepTime` дало бы отрицательную или заниженную
# на 24 часа продолжительность.

# %%
time_2400_table = pd.Series({
    "CRSDepTime = 2400": int((df["CRSDepTime"] == 2400).sum()),
    "CRSArrTime = 2400": int((df["CRSArrTime"] == 2400).sum()),
    "DepTime = 2400": int((df["DepTime"] == 2400).sum()),
    "ArrTime = 2400": int((df["ArrTime"] == 2400).sum()),
}).to_frame("count")
display(time_2400_table)

display(
    df.loc[df["ArrTime"] == 2400,
           ["FlightDate", "UniqueCarrier", "FlightNum", "CRSArrTime", "ArrTime",
            "ArrTime_Minutes", "ArrTime_DayShift", "ArrDelay"]].head(10)
)

# %% [markdown]
# Значение `2400` суммарно встречается 37 раз по четырём полям: 0 в `CRSDepTime`, 5 в `CRSArrTime`,
# 3 в `DepTime` и 29 в `ArrTime`. Оно всегда означает начало следующих суток (00:00). При
# преобразовании даёт 0 минут и `DayShift = 1`; задержка остаётся самостоятельным полем и не искажается.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].hist(df["DepTimeDifferenceModuloDay"].dropna(), bins=60, color="steelblue")
axes[0].set_title("Расхождение расчётного и фактического\nвремени отправления")
axes[0].set_xlabel("Модуль разности по времени суток, мин")
axes[0].set_ylabel("Число рейсов")

counts_2400 = pd.Series({
    "CRSDepTime": int((df["CRSDepTime"] == 2400).sum()),
    "CRSArrTime": int((df["CRSArrTime"] == 2400).sum()),
    "DepTime": int((df["DepTime"] == 2400).sum()),
    "ArrTime": int((df["ArrTime"] == 2400).sum()),
})
counts_2400.plot.bar(ax=axes[1], color="darkorange")
axes[1].set_title("Число значений 2400 по полям времени")
axes[1].set_xlabel("Поле")
axes[1].set_ylabel("Число записей, шт.")
axes[1].tick_params(axis="x", rotation=0)

fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_02_time_checks.png", dpi=150)
plt.show()

# %%
fig, ax = plt.subplots(figsize=(10, 4.5))
by_hour = df["ScheduledDepartureHour"].value_counts().sort_index()
ax.bar(by_hour.index.astype(int), by_hour.values, color="seagreen")
ax.set_title("Распределение плановых отправлений по часам суток")
ax.set_xlabel("Плановый час отправления, ч")
ax.set_ylabel("Число рейсов, шт.")
ax.set_xticks(range(0, 24))
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_02_departures_by_hour.png", dpi=150)
plt.show()

# %%
next_day_flights = (
    df.loc[next_day_arrival]
      .groupby(df["ScheduledDepartureHour"].astype("Int64"))
      .agg(
          flights=("Route", "size"),
          mean_arr_delay=("ArrDelay", "mean"),
          median_arr_delay=("ArrDelay", "median"),
      )
      .round(1)
)
display(next_day_flights)

# %% [markdown]
# Задержки рейсов, прибывающих на следующие сутки, немного выше: средняя 11,1 мин против 8,0 мин,
# медиана 1,0 против −2,0 мин, доля задержек не менее 15 мин — 29,9 % против 22,1 %. Но напрямую
# сравнивать эти группы нельзя: у них разный состав маршрутов, разная продолжительность и разное
# время суток, поэтому различие нельзя приписать переходу через полночь. Главный вывод иной: сам
# переход через полночь не является ни ошибкой данных, ни аномалией — это нормальное свойство
# расписания. Ошибкой было бы механическое вычитание времён.

# %% [markdown]
# ## Выводы по работе № 2

# %%
w02_summary = pd.Series({
    "Строк обработано": f"{len(df)}",
    "Некорректных дат": f"{int(invalid_date_count)}",
    "Несоответствий дня недели": f"{int(mismatch_count)}",
    "Недопустимых значений HHMM": f"{int(sum(r['invalid'] for r in time_validation_results))}",
    "Значений 2400 всего": f"{int(sum(r['value_2400'] for r in time_validation_results))}",
    "Рейсов с прибытием на следующие сутки": f"{int(next_day_arrival.sum())}",
    "Макс. расхождение DepTime и DepDelay, мин": f"{df['DepTimeDifferenceModuloDay'].max():.0f}",
    "Создано признаков": f"{len(created)}",
})
display(w02_summary.to_frame("Значение"))

# %% [markdown]
# 1. Календарная дата сформирована без ошибок: все 70 000 строк дали существующую дату, период
#    покрывает 366 дней 2008 года.
# 2. День недели во всех строках согласован с календарной датой по схеме 1–7, начиная с
#    понедельника; расхождений нет.
# 3. Формат `HHMM` проверен синтаксически: недопустимых значений (минуты > 59, часы > 24, дробные
#    коды) нет ни в одном из четырёх полей.
# 4. Значение `2400` встречается 37 раз и корректно преобразовано в 00:00 со сдвигом даты на сутки.
# 5. Расчётная плановая метка прибытия строится прибавлением `CRSElapsedTime` к метке отправления;
#    она не совпадает с `CRSArrTime` из-за часовых поясов, и это ожидаемо.
# 6. Восстановление фактического отправления через `DepDelay` проверено на явной базе 68 601 строки
#    (1 399 строк без `DepTime`/`DepDelay` в сравнение не входят): расхождение по модулю суток равно
#    нулю во всех строках базы, включая три строки с `DepTime = 2400`.
# 7. Переход через полночь затрагивает 1 758 рейсов (2,51 %): 89,6 % из них вылетают с 19:00 до
#    23:59, но 182 рейса — днём (дальние маршруты). Задержки таких рейсов немного выше (средняя
#    11,1 против 8,0 мин, медиана 1,0 против −2,0 мин, доля ≥ 15 мин 29,9 % против 22,1 %), однако
#    группы не сопоставимы по маршрутам и времени суток; переход через полночь — нормальное
#    свойство расписания, а не аномалия.
# 8. Ограничение: все метки — локальное время аэропортов; между разными часовыми поясами они
#    несопоставимы, и абсолютная разность времён отправления и прибытия не является
#    продолжительностью полёта.
# 9. Результат сохранён в `data/processed/flights_2008_time_processed.csv` и `.parquet`;
#    исходный файл не изменялся.
# 10. Для прогноза «до вылета» допустимы только плановые и календарные признаки; фактические
#     времена и задержки в такой модели использовать нельзя.
