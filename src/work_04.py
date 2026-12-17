# %% [markdown]
# # Компьютерная работа № 4. Описательный статистический анализ задержек авиарейсов
#
# **Цель работы** — освоить методы описательного статистического анализа задержек отправления и
# прибытия, исследовать форму распределения, рассчитать показатели центра и разброса, определить
# долю задержанных рейсов, выявить экстремальные наблюдения и корректно интерпретировать
# результаты с учётом особенностей авиационных данных.
#
# **Входные данные** — `data/processed/flights_2008_analysis_sample.parquet` (работа № 3).
#
# **Индивидуальное задание** — вариант 6 «Зависимость задержки от времени суток» (раздел 8).
# Дополнительно выполнено задание повышенной сложности — доверительный интервал для средней задержки.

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
# ## Шаг 1. Проверка аналитической выборки

# %%
analysis_df = pd.read_parquet(PROCESSED_DIR / "flights_2008_analysis_sample.parquet")
print("Размер аналитической выборки:", analysis_df.shape)

status_check = analysis_df[["Cancelled", "Diverted"]].value_counts(dropna=False)
display(status_check)

delay_missing = analysis_df[["DepDelay", "ArrDelay"]].isna().sum()
display(delay_missing)
print(analysis_df[["DepDelay", "ArrDelay"]].dtypes)

# %%
full_df = pd.read_parquet(PROCESSED_DIR / "flights_2008_quality_checked.parquet")
composition = pd.Series({
    "Исходный набор": len(full_df),
    "Выполненные и неперенаправленные": int(((full_df["Cancelled"] == 0)
                                             & (full_df["Diverted"] == 0)).sum()),
    "Аналитическая выборка": len(analysis_df),
    "Доля выборки от исходного набора, %": round(len(analysis_df) / len(full_df) * 100, 2),
})
display(composition.to_frame("Значение"))

# %% [markdown]
# В выборке отсутствуют отменённые и перенаправленные рейсы, пропусков в задержках нет. Объект
# анализа — **задержки среди выполненных неперенаправленных рейсов**, а не надёжность выполнения
# расписания: отмены оцениваются отдельно и составляют 2,02 % исходного набора.

# %% [markdown]
# ## Шаг 2. Расчёт основных описательных статистик

# %%
delay_columns = ["DepDelay", "ArrDelay"]

basic_statistics = analysis_df[delay_columns].describe(
    percentiles=[0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
).T
display(basic_statistics.round(2))

# %%
extended_statistics = pd.DataFrame(index=delay_columns)
extended_statistics["count"] = analysis_df[delay_columns].count()
extended_statistics["mean"] = analysis_df[delay_columns].mean()
extended_statistics["median"] = analysis_df[delay_columns].median()
extended_statistics["variance"] = analysis_df[delay_columns].var()
extended_statistics["std"] = analysis_df[delay_columns].std()
extended_statistics["minimum"] = analysis_df[delay_columns].min()
extended_statistics["maximum"] = analysis_df[delay_columns].max()
extended_statistics["q25"] = analysis_df[delay_columns].quantile(0.25)
extended_statistics["q75"] = analysis_df[delay_columns].quantile(0.75)
extended_statistics["iqr"] = extended_statistics["q75"] - extended_statistics["q25"]
extended_statistics["skewness"] = analysis_df[delay_columns].skew()

display(extended_statistics.round(2))

# %% [markdown]
# Ответы на вопросы шага 2:
#
# 1. В среднем задержка отправления больше: 9,92 мин против 8,08 мин по прибытию. Причина —
#    частичная компенсация задержки на маршруте.
# 2. Среднее превышает медиану на 10–11 мин (по отправлению 9,92 против −1, по прибытию 8,08 против −2).
# 3. Это признак правосторонней асимметрии: коэффициент асимметрии положителен у обоих признаков,
#    основная масса рейсов уходит и приходит вовремя или раньше, а редкие большие задержки тянут
#    среднее вверх.
# 4. Максимум (1148 мин) в 6,7 раза больше 99-го процентиля (170 мин) — одно наблюдение не
#    характерно для распределения.
# 5. Максимальное значение нельзя считать типичным: это редкое событие, а не «нормальный» рейс.
# 6. Обычный рейс лучше характеризует медиана (−2 мин по прибытию): она не зависит от нескольких
#    рейсов с задержкой в сотни минут.

# %% [markdown]
# ## Шаг 3. Расчёт доли ранних, своевременных и задержанных рейсов

# %%
def classify_delay(value):
    if pd.isna(value):
        return pd.NA
    if value < 0:
        return "Раньше расписания"
    if value < 15:
        return "От 0 до 14 минут"
    if value < 60:
        return "От 15 до 59 минут"
    if value < 180:
        return "От 60 до 179 минут"
    return "180 минут и более"


analysis_df["DepartureStatus"] = analysis_df["DepDelay"].apply(classify_delay)
analysis_df["ArrivalStatus"] = analysis_df["ArrDelay"].apply(classify_delay)


def category_summary(series):
    count = series.value_counts(dropna=False)
    share = series.value_counts(normalize=True, dropna=False) * 100
    return pd.DataFrame({"count": count, "share_percent": share})


departure_status_summary = category_summary(analysis_df["DepartureStatus"])
arrival_status_summary = category_summary(analysis_df["ArrivalStatus"])

display(departure_status_summary.round(2))
display(arrival_status_summary.round(2))

# %% [markdown]
# Правило классификации: раннее — `< 0`, затем `[0; 15)`, `[15; 60)`, `[60; 180)`, `≥ 180` минут.
# Границы заданы исследователем; они не являются нормативными.

# %% [markdown]
# ## Шаг 4. Расчёт долей для нескольких порогов

# %%
thresholds = [0, 15, 30, 60, 120, 180]

threshold_results = []
for threshold in thresholds:
    threshold_results.append({
        "threshold_minutes": threshold,
        "departure_count": int((analysis_df["DepDelay"] >= threshold).sum()),
        "departure_share_percent": float((analysis_df["DepDelay"] >= threshold).mean() * 100),
        "arrival_count": int((analysis_df["ArrDelay"] >= threshold).sum()),
        "arrival_share_percent": float((analysis_df["ArrDelay"] >= threshold).mean() * 100),
    })

threshold_table = pd.DataFrame(threshold_results)
display(threshold_table.round(2))

# %% [markdown]
# Фраза «доля задержанных рейсов» неполна без указания показателя (отправление или прибытие), порога,
# правила включения границы (`≥`, а не `>`) и состава выборки. При пороге 0 мин задержанными
# оказываются 47,2 % вылетов и 46,0 % прибытий, при 15 мин — 19,5 % и 22,3 %, при 60 мин — 6,1 % и
# 6,7 %, при 180 мин — 0,78 % и 0,84 %.

# %% [markdown]
# ## Шаг 5. Построение гистограммы задержки отправления

# %%
dep_low = analysis_df["DepDelay"].quantile(0.01)
dep_high = analysis_df["DepDelay"].quantile(0.99)
dep_central = analysis_df.loc[analysis_df["DepDelay"].between(dep_low, dep_high), "DepDelay"]

fig, ax = plt.subplots(figsize=(11, 5))
ax.hist(dep_central, bins=80, color="steelblue", edgecolor="white")
ax.axvline(analysis_df["DepDelay"].mean(), color="red", linestyle="--", linewidth=2, label="Среднее")
ax.axvline(analysis_df["DepDelay"].median(), color="black", linestyle="-", linewidth=2, label="Медиана")
ax.set_title("Центральные 98 % распределения задержки отправления")
ax.set_xlabel("Задержка отправления, мин")
ax.set_ylabel("Число рейсов, шт.")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_04_dep_delay_hist.png", dpi=150)
plt.show()

# %% [markdown]
# Показаны центральные 98 % значений (от 1-го до 99-го процентиля); наблюдения вне диапазона **не
# удалены** из расчёта, а только не отображены. Распределение одновершинное, с модой около нуля и
# заметной правой асимметрией.

# %% [markdown]
# ## Шаг 6. Построение гистограммы задержки прибытия

# %%
arr_low = analysis_df["ArrDelay"].quantile(0.01)
arr_high = analysis_df["ArrDelay"].quantile(0.99)
arr_central = analysis_df.loc[analysis_df["ArrDelay"].between(arr_low, arr_high), "ArrDelay"]

fig, ax = plt.subplots(figsize=(11, 5))
ax.hist(arr_central, bins=80, color="darkorange", edgecolor="white")
ax.axvline(analysis_df["ArrDelay"].mean(), color="red", linestyle="--", linewidth=2, label="Среднее")
ax.axvline(analysis_df["ArrDelay"].median(), color="black", linestyle="-", linewidth=2, label="Медиана")
ax.axvline(15, color="darkgreen", linestyle=":", linewidth=2, label="Порог 15 минут")
ax.set_title("Центральные 98 % распределения задержки прибытия")
ax.set_xlabel("Задержка прибытия, мин")
ax.set_ylabel("Число рейсов, шт.")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_04_arr_delay_hist.png", dpi=150)
plt.show()

# %% [markdown]
# Основная масса значений лежит в интервале от −30 до +40 мин; отрицательные задержки (раннее
# прибытие) составляют 54,0 % и являются нормой, а не ошибкой. Медиана смещена влево от нуля,
# среднее — вправо, правый хвост длинный: 99-й процентиль (170 мин) в 4,1 раза больше 90-го (41 мин).
# За порогом 15 минут находится 22,3 % рейсов.

# %% [markdown]
# ## Шаг 7. Сравнение задержек отправления и прибытия

# %%
comparison_low = min(analysis_df["DepDelay"].quantile(0.01), analysis_df["ArrDelay"].quantile(0.01))
comparison_high = max(analysis_df["DepDelay"].quantile(0.99), analysis_df["ArrDelay"].quantile(0.99))

plot_sample = analysis_df.loc[
    analysis_df["DepDelay"].between(comparison_low, comparison_high)
    & analysis_df["ArrDelay"].between(comparison_low, comparison_high)
]

fig, ax = plt.subplots(figsize=(11, 5))
ax.hist(plot_sample["DepDelay"], bins=80, alpha=0.55, label="Задержка отправления", color="steelblue")
ax.hist(plot_sample["ArrDelay"], bins=80, alpha=0.55, label="Задержка прибытия", color="darkorange")
ax.set_title("Сравнение распределений задержки отправления и прибытия")
ax.set_xlabel("Задержка, мин")
ax.set_ylabel("Число рейсов, шт.")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_04_overlay.png", dpi=150)
plt.show()

print("Выборка для графика:", len(plot_sample), "из", len(analysis_df),
      f"({len(plot_sample) / len(analysis_df) * 100:.1f}%)")

# %% [markdown]
# Распределение прибытия сдвинуто влево относительно отправления и имеет более высокий узкий пик
# около нуля: часть задержки отправления компенсируется на маршруте. Оба распределения построены на
# одной выборке, с одинаковыми границами и числом интервалов.

# %% [markdown]
# ## Шаг 8. Построение диаграмм размаха

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, show_fliers, title in [
    (axes[0], False, "Без отображения отдельных выбросов"),
    (axes[1], True, "Полный boxplot"),
]:
    ax.boxplot(
        [analysis_df["DepDelay"].dropna(), analysis_df["ArrDelay"].dropna()],
        tick_labels=["Отправление", "Прибытие"],
        showfliers=show_fliers,
    )
    ax.set_title(f"Задержки: {title.lower()}")
    ax.set_ylabel("Задержка, мин")
    ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_04_boxplot.png", dpi=150)
plt.show()

# %% [markdown]
# На полном boxplot центральная часть сжата в узкую полосу, а выбросы образуют длинную цепочку до
# 1148 мин: масштаб задаёт правый хвост, поэтому квартили визуально теряются. Это и есть причина,
# по которой при длинном хвосте показывают вариант без выбросов, указывая это в подписи.

# %% [markdown]
# ## Шаг 9. Поиск статистических выбросов методом IQR

# %%
q1 = analysis_df["ArrDelay"].quantile(0.25)
q3 = analysis_df["ArrDelay"].quantile(0.75)
iqr = q3 - q1

lower_iqr_bound = q1 - 1.5 * iqr
upper_iqr_bound = q3 + 1.5 * iqr

print("Первый квартиль:", q1)
print("Третий квартиль:", q3)
print("Межквартильный размах:", iqr)
print("Нижняя граница:", lower_iqr_bound)
print("Верхняя граница:", upper_iqr_bound)

analysis_df["ArrDelayIQRFlag"] = (
    (analysis_df["ArrDelay"] < lower_iqr_bound) | (analysis_df["ArrDelay"] > upper_iqr_bound)
)
iqr_outlier_count = int(analysis_df["ArrDelayIQRFlag"].sum())
iqr_outlier_share = analysis_df["ArrDelayIQRFlag"].mean() * 100

above_upper_count = int((analysis_df["ArrDelay"] > upper_iqr_bound).sum())
below_lower_count = int((analysis_df["ArrDelay"] < lower_iqr_bound).sum())

print("Выбросов выше верхней границы (45 мин):", above_upper_count,
      f"({above_upper_count / len(analysis_df) * 100:.2f}%)")
print("Выбросов ниже нижней границы (−43 мин):", below_lower_count,
      f"({below_lower_count / len(analysis_df) * 100:.2f}%)")
print("Число статистических выбросов (двустороннее правило):", iqr_outlier_count)
print(f"Доля статистических выбросов: {iqr_outlier_share:.2f}%")

# %%
outlier_comparison = pd.Series({
    "Статистические выбросы (IQR)": iqr_outlier_count,
    "Нарушения предметного порога (≥ 180 мин)": int((analysis_df["ArrDelay"] >= 180).sum()),
    "Из них подтверждены причинами задержки": int(
        ((analysis_df["ArrDelay"] >= 180) & analysis_df["DelayReasonSum"].notna()).sum()),
    "Выбросы IQR с известными причинами": int(
        (analysis_df["ArrDelayIQRFlag"] & analysis_df["DelayReasonSum"].notna()).sum()),
})
display(outlier_comparison.to_frame("Рейсов"))

# %% [markdown]
# Флаг IQR означает только статистическую удалённость. При границах (−43; 45) мин выше верхней
# границы (45 мин) находятся 6 198 рейсов (9,06 %), ниже нижней (−43 мин) — 62 рейса (0,09 %);
# всего двустороннее правило выделяет 6 260 рейсов (9,15 %). Среди верхних «выбросов» преобладают
# обычные задержки 45–120 мин, и лишь 575 рейсов (0,84 %) превышают предметный порог 180 мин.
# Все значения за предметным порогом имеют заполненные причины задержки, то есть подтверждены
# источником. Ни один выброс не удаляется.

# %% [markdown]
# ## Шаг 10. Исследование экстремальных задержек

# %%
extreme_columns = [
    "FlightDate", "UniqueCarrier", "FlightNum", "TailNum", "Origin", "Dest",
    "CRSDepTime", "DepTime", "DepDelay", "CRSArrTime", "ArrTime", "ArrDelay",
    "ActualElapsedTime", "CRSElapsedTime", "CarrierDelay", "WeatherDelay",
    "NASDelay", "SecurityDelay", "LateAircraftDelay", "DelayChangeDuringFlight",
]
available_extreme_columns = [c for c in extreme_columns if c in analysis_df.columns]

largest_arrival_delays = (
    analysis_df.sort_values("ArrDelay", ascending=False)[available_extreme_columns].head(20)
)
display(largest_arrival_delays)

earliest_arrivals = (
    analysis_df.sort_values("ArrDelay", ascending=True)[available_extreme_columns].head(20)
)
display(earliest_arrivals)

# %%
top_delay = largest_arrival_delays.iloc[0]
print("Максимальная задержка прибытия:", top_delay["ArrDelay"], "мин,",
      top_delay["UniqueCarrier"], top_delay["FlightNum"],
      f"{top_delay['Origin']}→{top_delay['Dest']}", str(top_delay["FlightDate"])[:10])
print("Причина в категориях:", {
    "Carrier": top_delay["CarrierDelay"], "Weather": top_delay["WeatherDelay"],
    "NAS": top_delay["NASDelay"], "Security": top_delay["SecurityDelay"],
    "LateAircraft": top_delay["LateAircraftDelay"],
})
print("Сумма причин равна ArrDelay:",
      float(top_delay[["CarrierDelay", "WeatherDelay", "NASDelay",
                       "SecurityDelay", "LateAircraftDelay"]].sum())
      == float(top_delay["ArrDelay"]))

max_arrival_flight = analysis_df.loc[analysis_df["ArrDelay"].idxmax()]
reason_columns = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
max_reason_sum = float(max_arrival_flight[reason_columns].sum())
max_balance = float(
    max_arrival_flight["DepDelay"] + max_arrival_flight["ActualElapsedTime"]
    - max_arrival_flight["CRSElapsedTime"]
)
print("\nОбразцовый разбор максимума:")
print("Рейс:", max_arrival_flight["UniqueCarrier"], max_arrival_flight["FlightNum"],
      f"{max_arrival_flight['Origin']}→{max_arrival_flight['Dest']}",
      str(max_arrival_flight["FlightDate"])[:10])
print("Плановое/фактическое отправление:", max_arrival_flight["CRSDepTime"],
      "/", max_arrival_flight["DepTime"], "| DepDelay:", max_arrival_flight["DepDelay"])
print("Плановое/фактическое прибытие:", max_arrival_flight["CRSArrTime"],
      "/", max_arrival_flight["ArrTime"], "| ArrDelay:", max_arrival_flight["ArrDelay"])
print("Фактическая/плановая продолжительность:",
      max_arrival_flight["ActualElapsedTime"], "/", max_arrival_flight["CRSElapsedTime"])
print("Баланс DepDelay + ActualElapsedTime − CRSElapsedTime =", max_balance)
print("Сумма причин:", max_reason_sum, "| ArrDelay:", max_arrival_flight["ArrDelay"],
      "| совпадение:", np.isclose(max_reason_sum, max_arrival_flight["ArrDelay"]))
print("Статус: Cancelled =", max_arrival_flight["Cancelled"],
      "| Diverted =", max_arrival_flight["Diverted"])

# %% [markdown]
# Для экстремальных случаев проверено: `ArrDelay` согласуется с `DepDelay` и продолжительностями;
# причины заполнены; рейсы не отменены и не перенаправлены; плановые и фактические времена корректны.
# Образцовый разбор максимума — NW 398 (SMF→MSP, 30.10.2008): плановое отправление 12:05,
# фактическое 07:11 следующих суток (DepDelay 1146 мин); плановое прибытие 17:36, фактическое 12:44
# следующих суток (ArrDelay 1148 мин). Баланс: 1146 + 213 − 211 = 1148 мин; сумма причин
# CarrierDelay 1146 + NASDelay 2 = 1148 мин; рейс выполнен, не отменён и не перенаправлен.
# Это реальное нерегулярное событие, а не ошибка регистрации. Наиболее ранние прибытия (−68 мин)
# также согласованы с расписанием; объяснять их только попутным ветром нельзя, так как метеоданных
# в наборе нет.

# %% [markdown]
# ## Шаг 11. Анализ изменения задержки между отправлением и прибытием

# %%
analysis_df["DelayChange"] = analysis_df["ArrDelay"] - analysis_df["DepDelay"]

delay_change_statistics = analysis_df["DelayChange"].describe(
    percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
)
display(delay_change_statistics.round(2))


def classify_delay_change(value):
    if pd.isna(value):
        return pd.NA
    if value < 0:
        return "Задержка уменьшилась"
    if value > 0:
        return "Задержка увеличилась"
    return "Без изменения"


analysis_df["DelayChangeStatus"] = analysis_df["DelayChange"].apply(classify_delay_change)
delay_change_summary = category_summary(analysis_df["DelayChangeStatus"])
display(delay_change_summary.round(2))

# %%
change_low = analysis_df["DelayChange"].quantile(0.01)
change_high = analysis_df["DelayChange"].quantile(0.99)
delay_change_central = analysis_df.loc[
    analysis_df["DelayChange"].between(change_low, change_high), "DelayChange"
]

fig, ax = plt.subplots(figsize=(11, 5))
ax.hist(delay_change_central, bins=80, color="mediumpurple", edgecolor="white")
ax.axvline(0, color="black", linestyle="--", linewidth=2)
ax.set_title("Изменение задержки между отправлением и прибытием (центральные 98 %)")
ax.set_xlabel("ArrDelay − DepDelay, мин")
ax.set_ylabel("Число рейсов, шт.")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_04_delay_change_hist.png", dpi=150)
plt.show()

# %% [markdown]
# Изменение задержки нужно читать на двух уровнях. По всем 68 417 рейсам `ArrDelay − DepDelay`
# в среднем равно −1,83 мин, медиана — −3 мин; задержка уменьшилась у 62,0 % рейсов, увеличилась
# у 34,2 %, не изменилась у 3,8 %. Сюда входит и раннее прибытие рейсов, вылетевших вовремя,
# поэтому это изменение не тождественно компенсации задержки. Среди 13 344 рейсов, вылетевших
# с задержкой не менее 15 мин, 61,0 % сократили задержку к прибытию, 36,0 % увеличили, 3,0 % не
# изменили; среднее уменьшение — 0,76 мин, медиана — 4,00 мин; лишь 16,1 % прибыли с задержкой
# менее 15 мин. Типичный задержавшийся рейс сокращает задержку на несколько минут, а среднее
# невелико из-за преобладания малых сокращений и меньшинства рейсов с большим резервом расписания.

# %% [markdown]
# ## Шаг 12. Исследование связи задержки отправления и прибытия

# %%
sample_size = min(50_000, len(analysis_df))
scatter_sample = analysis_df.sample(n=sample_size, random_state=42)

plot_min = min(scatter_sample["DepDelay"].quantile(0.01), scatter_sample["ArrDelay"].quantile(0.01))
plot_max = max(scatter_sample["DepDelay"].quantile(0.99), scatter_sample["ArrDelay"].quantile(0.99))

fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(scatter_sample["DepDelay"], scatter_sample["ArrDelay"], alpha=0.15, s=10, color="steelblue")
ax.plot([plot_min, plot_max], [plot_min, plot_max], color="red", linestyle="--",
        label="ArrDelay = DepDelay")
ax.set_xlim(plot_min, plot_max)
ax.set_ylim(plot_min, plot_max)
ax.set_title("Связь задержки отправления и прибытия")
ax.set_xlabel("Задержка отправления, мин")
ax.set_ylabel("Задержка прибытия, мин")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_04_scatter.png", dpi=150)
plt.show()

# %%
pearson_correlation = analysis_df[["DepDelay", "ArrDelay"]].corr(method="pearson").iloc[0, 1]
spearman_correlation = analysis_df[["DepDelay", "ArrDelay"]].corr(method="spearman").iloc[0, 1]
print(f"Корреляция Пирсона: {pearson_correlation:.3f}")
print(f"Корреляция Спирмена: {spearman_correlation:.3f}")

# %% [markdown]
# Облако точек вытянуто вдоль линии `ArrDelay = DepDelay`, но часть точек лежит ниже неё — это рейсы,
# сократившие задержку. Пирсон 0,930 отражает сильную линейную связь, Спирмен 0,665 — умеренную
# монотонную: различие возникает из-за нелинейности и выбросов, которые сильно влияют на Пирсона.
# Высокая корреляция не означает совпадения задержек и не доказывает причинность: связь ожидаема,
# поскольку задержка вылета обычно переносится на прибытие.

# %% [markdown]
# ## Шаг 13. Анализ компенсации задержки отправления

# %%
departure_delayed = analysis_df.loc[analysis_df["DepDelay"] >= 15].copy()
departure_delayed["RecoveredMinutes"] = departure_delayed["DepDelay"] - departure_delayed["ArrDelay"]

recovery_summary = pd.Series({
    "Число рейсов с DepDelay >= 15": len(departure_delayed),
    "Задержка уменьшилась, %": (departure_delayed["RecoveredMinutes"] > 0).mean() * 100,
    "Задержка не изменилась, %": (departure_delayed["RecoveredMinutes"] == 0).mean() * 100,
    "Задержка увеличилась, %": (departure_delayed["RecoveredMinutes"] < 0).mean() * 100,
    "Среднее уменьшение задержки, мин": departure_delayed["RecoveredMinutes"].mean(),
    "Медианное уменьшение задержки, мин": departure_delayed["RecoveredMinutes"].median(),
})
display(recovery_summary.round(2))

# %%
recovered_to_below_15 = (departure_delayed["ArrDelay"] < 15).mean() * 100
print(f"Доля рейсов, снизивших задержку прибытия до уровня менее 15 минут: {recovered_to_below_15:.2f}%")

# %% [markdown]
# Из 13 344 рейсов, вылетевших с задержкой не менее 15 минут, 61,0 % сократили задержку к прибытию,
# 36,0 % увеличили её, 3,0 % не изменили; среднее уменьшение — 0,76 мин, медиана — 4,00 мин;
# только 16,1 % прибыли с задержкой менее 15 минут. Термин «компенсация в воздухе» здесь
# неприменим: разность включает руление до и после полёта и запас расписания.

# %% [markdown]
# ## Шаг 14. Сравнение среднего и медианы по месяцам

# %%
monthly_delay_summary = (
    analysis_df.groupby("Month")
    .agg(
        flight_count=("ArrDelay", "size"),
        mean_arrival_delay=("ArrDelay", "mean"),
        median_arrival_delay=("ArrDelay", "median"),
        p90_arrival_delay=("ArrDelay", lambda values: values.quantile(0.90)),
        delayed_15_share=("ArrDelay", lambda values: (values >= 15).mean() * 100),
    )
    .reset_index()
)
display(monthly_delay_summary.round(2))

# %%
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(monthly_delay_summary["Month"], monthly_delay_summary["mean_arrival_delay"],
        marker="o", label="Средняя задержка")
ax.plot(monthly_delay_summary["Month"], monthly_delay_summary["median_arrival_delay"],
        marker="s", label="Медианная задержка")
ax.set_xticks(range(1, 13))
ax.set_title("Средняя и медианная задержка прибытия по месяцам")
ax.set_xlabel("Месяц")
ax.set_ylabel("Задержка прибытия, мин")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_04_monthly.png", dpi=150)
plt.show()

# %% [markdown]
# Наибольшая средняя задержка прибытия — в декабре (16,80 мин); далее идут июнь (13,13 мин) и
# февраль (12,98 мин). Минимум — в октябре (0,53 мин), близко к нему сентябрь (0,58 мин).
# Медиана ведёт себя иначе: она остаётся в диапазоне от −5 до +2 мин и лидера по среднему не
# повторяет. Это означает, что сезонный рост среднего создают редкие большие задержки, а не
# сдвиг всего распределения. Приписывать различие погоде нельзя: смешиваются сезонность, состав
# перевозчиков, загрузка аэропортов и праздничные пики.

# %% [markdown]
# ## Шаг 15. Построение эмпирической функции распределения

# %%
arr_delay_sorted = np.sort(analysis_df["ArrDelay"].dropna().to_numpy())
cumulative_probability = np.arange(1, len(arr_delay_sorted) + 1) / len(arr_delay_sorted)

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(arr_delay_sorted, cumulative_probability, color="darkorange")
ax.axvline(15, color="red", linestyle="--", label="15 минут")
ax.axhline(0.90, color="gray", linestyle=":", label="90 % рейсов")
ax.set_xlim(analysis_df["ArrDelay"].quantile(0.01), analysis_df["ArrDelay"].quantile(0.99))
ax.set_title("Эмпирическая функция распределения задержки прибытия")
ax.set_xlabel("Задержка прибытия, мин")
ax.set_ylabel("Доля рейсов с задержкой не более указанной")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_04_edf.png", dpi=150)
plt.show()

# %%
edf_points = pd.Series({
    "Доля рейсов с ArrDelay ≤ 0, %": float((analysis_df["ArrDelay"] <= 0).mean() * 100),
    "Доля рейсов с ArrDelay ≤ 15, %": float((analysis_df["ArrDelay"] <= 15).mean() * 100),
    "90-й процентиль, мин": float(analysis_df["ArrDelay"].quantile(0.90)),
    "95-й процентиль, мин": float(analysis_df["ArrDelay"].quantile(0.95)),
    "Доля рейсов с ArrDelay ≤ 60, %": float((analysis_df["ArrDelay"] <= 60).mean() * 100),
})
display(edf_points.round(2).to_frame("Значение"))

# %% [markdown]
# Функция распределения позволяет читать результат без гистограммы: 56,6 % рейсов прибыли не позже
# расписания (`ArrDelay ≤ 0`), 78,6 % имели `ArrDelay ≤ 15` мин, 90 % уложились в 41 мин. При этом
# доля `ArrDelay ≥ 15` мин равна 22,3 %, а доля строго больше 15 мин — 21,4 %: граница 15 мин
# входит в обе категории, поэтому правило включения границы нужно указывать всегда.

# %% [markdown]
# ## Шаг 16. Сохранение результатов

# %%
extended_statistics.to_csv(REPORTS_DIR / "work_04_delay_statistics.csv")
threshold_table.to_csv(REPORTS_DIR / "work_04_delay_thresholds.csv", index=False)
monthly_delay_summary.to_csv(REPORTS_DIR / "work_04_monthly_summary.csv", index=False)
analysis_df.to_parquet(PROCESSED_DIR / "flights_2008_delay_analysis.parquet", index=False)

print("Сохранено:", "work_04_delay_statistics.csv, work_04_delay_thresholds.csv, "
      "work_04_monthly_summary.csv, flights_2008_delay_analysis.parquet")

# %% [markdown]
# ## 8. Индивидуальное задание. Вариант 6. Зависимость задержки от времени суток

# %%
by_hour = (
    analysis_df.assign(hour=analysis_df["ScheduledDepartureHour"].astype(int))
    .groupby("hour")
    .agg(
        flights=("ArrDelay", "size"),
        mean_dep_delay=("DepDelay", "mean"),
        median_dep_delay=("DepDelay", "median"),
        mean_arr_delay=("ArrDelay", "mean"),
        median_arr_delay=("ArrDelay", "median"),
        p90_arr_delay=("ArrDelay", lambda values: values.quantile(0.90)),
        q25_arr_delay=("ArrDelay", lambda values: values.quantile(0.25)),
        q75_arr_delay=("ArrDelay", lambda values: values.quantile(0.75)),
        delayed_15_share=("ArrDelay", lambda values: (values >= 15).mean() * 100),
    )
)
by_hour["iqr_arr_delay"] = by_hour["q75_arr_delay"] - by_hour["q25_arr_delay"]
by_hour = by_hour[
    ["flights", "mean_dep_delay", "median_dep_delay", "mean_arr_delay",
     "median_arr_delay", "p90_arr_delay", "iqr_arr_delay", "delayed_15_share"]
].round(1)
display(by_hour)
by_hour.to_csv(REPORTS_DIR / "work_04_hourly_summary.csv")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(by_hour.index, by_hour["mean_arr_delay"], marker="o", label="Средняя ArrDelay")
axes[0].plot(by_hour.index, by_hour["median_arr_delay"], marker="s", label="Медианная ArrDelay")
axes[0].set_title("Средняя и медианная задержка прибытия по часу вылета")
axes[0].set_xlabel("Плановый час отправления, ч")
axes[0].set_ylabel("Задержка прибытия, мин")
axes[0].set_xticks(range(0, 24, 2))
axes[0].legend()

axes[1].bar(by_hour.index, by_hour["delayed_15_share"], color="seagreen")
axes[1].set_title("Доля рейсов с задержкой прибытия ≥ 15 минут")
axes[1].set_xlabel("Плановый час отправления, ч")
axes[1].set_ylabel("Доля рейсов, %")
axes[1].set_xticks(range(0, 24, 2))
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_04_by_hour.png", dpi=150)
plt.show()

# %%
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.bar(by_hour.index, by_hour["flights"], color="steelblue")
ax.set_title("Число рейсов по плановому часу отправления")
ax.set_xlabel("Плановый час отправления, ч")
ax.set_ylabel("Число рейсов, шт.")
ax.set_xticks(range(0, 24))
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_04_by_hour_count.png", dpi=150)
plt.show()

# %%
hour_contrast = pd.Series({
    "Минимум средней ArrDelay, час": int(by_hour["mean_arr_delay"].idxmin()),
    "Минимум средней ArrDelay, мин": float(by_hour["mean_arr_delay"].min()),
    "Максимум средней ArrDelay, час": int(by_hour["mean_arr_delay"].idxmax()),
    "Максимум средней ArrDelay, мин": float(by_hour["mean_arr_delay"].max()),
    "Минимум доли ≥ 15 мин, %": float(by_hour.loc[6:8, "delayed_15_share"].min()),
    "Доля ≥ 15 мин в 19:00, %": float(by_hour.loc[19, "delayed_15_share"]),
})
display(hour_contrast.round(2).to_frame("Значение"))

# %% [markdown]
# Зависимость от времени суток выражена, но не строго монотонна: средняя задержка прибытия растёт
# с 0,5 мин при вылете в 06:00 до 15,2 мин в 19:00, доля задержек не менее 15 минут — с 11,3 %
# при вылете в 06:00 до 31,9 % в 20:00. В 02:00 средняя равна −3,8 мин, но это лишь 6 рейсов;
# после 20:00 средняя снижается (14,8 → 8,8 мин к 22:00), а группы 22:00–23:59 малочисленны
# (847 и 303 рейса), поэтому их средние менее устойчивы.
#
# Медиана меняется умереннее — от −5 до +2 мин, — однако устойчивые показатели разброса растут:
# IQR увеличивается с 15 мин в 06:00 до 30–31 мин в 18–20:00, 90-й процентиль — с 16 мин в 06:00
# до 68 мин в 19:00. Значит, к вечеру возрастают и разброс, и частота крупных задержек, тогда как
# типичная (медианная) задержка увеличивается слабее.
#
# Такая картина согласуется с **гипотезой накопления задержек к концу дня**: утренний борт начинает
# день по расписанию, а к вечеру задержки предыдущих рейсов переносятся на следующие. Однако это
# лишь описательное соответствие: время суток коррелирует с загрузкой аэропортов, расписанием
# стыковок, погодными условиями и составом перевозчиков, поэтому причинный вывод по этим данным
# сделать нельзя. После 21:00 средняя снижается, что может быть связано с дальними рейсами и
# уменьшением числа конкурирующих рейсов; группа 22:00–23:59 малочисленна.

# %% [markdown]
# ## 9. Дополнительное задание повышенной сложности. Доверительный интервал для средней задержки

# %%
arr_delay = analysis_df["ArrDelay"].dropna()
mean_value = arr_delay.mean()
std_value = arr_delay.std()
sample_size_arr = arr_delay.count()
standard_error = std_value / np.sqrt(sample_size_arr)
lower_bound = mean_value - 1.96 * standard_error
upper_bound = mean_value + 1.96 * standard_error

print(f"Средняя задержка: {mean_value:.2f} мин")
print(f"95%-й доверительный интервал: [{lower_bound:.2f}; {upper_bound:.2f}] мин")
print(f"Стандартная ошибка: {standard_error:.3f} мин")

# %% [markdown]
# Интервал узкий (ширина около 0,57 мин) из-за большого числа наблюдений. Это не означает
# отсутствия систематических ошибок: выборка не является простой случайной из генеральной
# совокупности всех рейсов, она охватывает один год и один рынок. Узкий интервал характеризует
# только случайную ошибку оценки среднего, но не смещение данных и не переносимость результата на
# другие годы, страны и перевозчиков.

# %% [markdown]
# ## Выводы по работе № 4

# %%
w04_summary = pd.Series({
    "Аналитическая выборка": f"{len(analysis_df)}",
    "Средняя ArrDelay, мин": f"{analysis_df['ArrDelay'].mean():.2f}",
    "Медианная ArrDelay, мин": f"{analysis_df['ArrDelay'].median():.1f}",
    "Средняя DepDelay, мин": f"{analysis_df['DepDelay'].mean():.2f}",
    "Медианная DepDelay, мин": f"{analysis_df['DepDelay'].median():.1f}",
    "90-й процентиль ArrDelay, мин": f"{analysis_df['ArrDelay'].quantile(0.90):.0f}",
    "95-й процентиль ArrDelay, мин": f"{analysis_df['ArrDelay'].quantile(0.95):.0f}",
    "Доля ArrDelay ≥ 15, %": f"{(analysis_df['ArrDelay'] >= 15).mean() * 100:.1f}",
    "Доля ArrDelay ≥ 60, %": f"{(analysis_df['ArrDelay'] >= 60).mean() * 100:.1f}",
    "Доля ArrDelay ≥ 180, %": f"{(analysis_df['ArrDelay'] >= 180).mean() * 100:.2f}",
    "Асимметрия ArrDelay": f"{analysis_df['ArrDelay'].skew():.2f}",
    "Пирсон DepDelay/ArrDelay": f"{pearson_correlation:.3f}",
    "Спирмен DepDelay/ArrDelay": f"{spearman_correlation:.3f}",
    "Медианное изменение задержки, мин": f"{analysis_df['DelayChange'].median():.0f}",
})
display(w04_summary.to_frame("Значение"))

# %% [markdown]
# 1. Объект анализа — 68 417 выполненных неперенаправленных рейсов; отменённые (2,02 %) и
#    перенаправленные (0,24 %) исключены, поэтому результаты описывают задержки выполненных рейсов,
#    а не надёжность расписания в целом.
# 2. Средняя задержка прибытия 8,08 мин при медиане −2 мин; средняя задержка отправления 9,92 мин
#    при медиане −1 мин. Среднее больше медианы, коэффициент асимметрии положителен — распределение
#    имеет длинный правый хвост.
# 3. 90-й процентиль задержки прибытия — 41 мин, 95-й — 74 мин, 99-й — 170 мин, максимум — 1148 мин.
#    Высокие процентили информативнее среднего для оценки эксплуатационной устойчивости.
# 4. Доля рейсов с задержкой прибытия не менее 15 мин — 22,3 %, не менее 60 мин — 6,7 %,
#    не менее 180 мин — 0,84 %. Доли зависят от порога и правила включения границы, что и показано
#    таблицей порогов.
# 5. Раннее прибытие — норма: 54,0 % рейсов прибыли раньше расписания, и отрицательная задержка не
#    является ошибкой данных.
# 6. Задержка прибытия связана с задержкой отправления: Пирсон 0,930, Спирмен 0,665. Различие
#    коэффициентов указывает на нелинейность и влияние выбросов.
# 7. По всем 68 417 рейсам ArrDelay − DepDelay в среднем равно −1,83 мин (медиана −3 мин),
#    сокращение задержки — у 62,0 %; сюда входит раннее прибытие вылетевших вовремя, поэтому это
#    не только компенсация задержки. Среди 13 344 рейсов с DepDelay ≥ 15 мин 61,0 % сократили
#    задержку, среднее уменьшение — 0,76 мин, медиана — 4,00 мин; только 16,1 % прибыли с
#    задержкой менее 15 мин.
# 8. Двустороннее правило IQR (границы −43 и 45 мин) выделяет 6 260 рейсов (9,15 %): 6 198 выше
#    45 мин и 62 ниже −43 мин. Это непригодный индикатор аномалии при данном распределении;
#    предметный порог 180 мин выделяет 575 рейсов (0,84 %) и содержательно осмыслен.
# 9. Экстремальные задержки подтверждены категориями причин и логически согласованы, поэтому
#    удалять их нельзя. Максимум — NW 398 (SMF→MSP, 30.10.2008): DepDelay 1146 мин, ArrDelay
#    1148 мин, 1146 + 213 − 211 = 1148, причины CarrierDelay 1146 + NASDelay 2 = 1148; это
#    реальное нерегулярное событие, а не ошибка данных.
# 10. Задержка зависит от времени суток: средняя растёт с 0,5 мин в 06:00 до 15,2 мин в 19:00,
#     доля задержек ≥ 15 мин — с 11,3 % до 31,9 % в 20:00; медиана меняется от −5 до +2 мин, но
#     IQR растёт с 15 до 30–31 мин, а 90-й процентиль — с 16 до 68 мин. Это согласуется с
#     накоплением задержек к концу дня, но не доказывает причинность; группы 22–23 ч малочисленны.
# 11. По месяцам средняя задержка максимальна в декабре (16,80 мин), затем идут июнь (13,13 мин) и
#     февраль (12,98 мин); минимальна — в октябре (0,53 мин), затем в сентябре (0,58 мин); медиана
#     при этом меняется слабо, то есть сезонный рост создают редкие крупные задержки.
# 12. 95%-й доверительный интервал средней задержки прибытия — [7,80; 8,37] мин; узость интервала
#     не устраняет смещение выборки.
# 13. Ограничения: один год и один рынок; нет метеоданных, загрузки и характеристик ВС; время
#     задано в локальных часовых поясах; причины задержки известны только при задержке ≥ 15 мин.
