# %% [markdown]
# # Компьютерная работа № 1. Первичный аудит и составление паспорта набора данных
#
# **Цель работы** — изучить структуру набора данных о выполнении авиарейсов, определить смысл и типы
# переменных, исследовать полноту данных и составить формализованный паспорт набора.
#
# **Исходные данные.** Файл `data/flights_2008.csv`: 70 000 строк, период 01.01.2008–31.12.2008.
# Это **учебная выборка**, а не полный набор BTS за 2008 год (в полном наборе около 7 млн рейсов,
# здесь в среднем 191 рейс в сутки). В соответствии с п. 2.2 методических указаний факт использования
# выборки фиксируется во всех выводах и отчётах.
#
# **Индивидуальное задание** — вариант 2 «Аэропорты» (раздел 5.13).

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
# ## 2.2. Загрузка файла

# %%
df = pd.read_csv(DATA_PATH, low_memory=False)

print("Размер таблицы:", df.shape)
display(df.head())

# %% [markdown]
# ## 2.3. Проверка наличия обязательных полей

# %%
required_columns = {
    "Year", "Month", "DayofMonth", "DayOfWeek",
    "DepTime", "CRSDepTime", "ArrTime", "CRSArrTime",
    "UniqueCarrier", "FlightNum", "TailNum",
    "ActualElapsedTime", "CRSElapsedTime", "AirTime",
    "ArrDelay", "DepDelay", "Origin", "Dest", "Distance",
    "TaxiIn", "TaxiOut", "Cancelled", "CancellationCode",
    "Diverted", "CarrierDelay", "WeatherDelay", "NASDelay",
    "SecurityDelay", "LateAircraftDelay",
}

missing_columns = required_columns - set(df.columns)
if missing_columns:
    raise ValueError(f"В файле отсутствуют обязательные поля: {sorted(missing_columns)}")
print("Все обязательные поля присутствуют.")

# %% [markdown]
# ## 2.4. Сохранение копии исходных данных

# %%
df_raw = df.copy()
print("Создана копия исходных данных: df_raw,", df_raw.shape)

# %% [markdown]
# ## Шаг 1. Определение размера таблицы

# %%
n_rows, n_columns = df.shape
print("Число строк:", n_rows)
print("Число столбцов:", n_columns)
print("Анализируется учебная выборка из полного набора 2008 года, а не полный набор.")

# %% [markdown]
# ## Шаг 2. Просмотр начала и конца таблицы

# %%
display(df.head(10))
display(df.tail(10))

# %% [markdown]
# ## Шаг 3. Получение информации о типах данных

# %%
df.info(show_counts=True)

# %%
type_table = pd.DataFrame({
    "column": df.columns,
    "dtype": df.dtypes.astype(str).values,
})
display(type_table)

# %% [markdown]
# Признаки, целочисленные по смыслу (`DepTime`, `ArrTime`, `ArrDelay`, `DepDelay`, `TaxiIn`, `TaxiOut`,
# `ActualElapsedTime`, `AirTime`, `CRSElapsedTime`, категории причин задержки), загружены как `float64`.
# Причина — наличие пропусков: pandas не может хранить `NaN` в `int64`, поэтому поднимает тип до
# плавающего. `CRSDepTime` и `CRSArrTime` остались `int64`, так как плановое время заполнено всегда.

# %% [markdown]
# ## Шаг 4. Оценка используемой памяти

# %%
memory_bytes = df.memory_usage(deep=True).sum()
memory_mb = memory_bytes / 1024**2
print(f"Объём памяти: {memory_mb:.2f} Мбайт")

memory_by_column = (
    df.memory_usage(deep=True)
      .sort_values(ascending=False)
      .rename("bytes")
      .to_frame()
)
memory_by_column["megabytes"] = memory_by_column["bytes"] / 1024**2
display(memory_by_column.head(10))

# %% [markdown]
# Основной объём занимают строковые поля (`Origin`, `Dest`, `TailNum`, `UniqueCarrier`): они хранятся
# как `object` и требуют указателей на строки. Перевод в `category` сократил бы память в разы, но
# меняет тип хранения, поэтому в работе № 1 он не выполняется.

# %% [markdown]
# ## Шаг 5. Формирование таблицы пропусков

# %%
missing_table = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_share_percent": df.isna().mean() * 100,
}).sort_values("missing_share_percent", ascending=False)

display(missing_table.round(2))

# %% [markdown]
# Интерпретация пропусков:
#
# * `CancellationCode` — 97,98 %: заполняется только у отменённых рейсов (1411 строк). Пропуск
#   структурный, дефектом не является.
# * пять категорий причин задержки — 78,21 %: публикуются только для рейсов с задержкой прибытия
#   не менее 15 минут, что подтверждается в работе № 3. Пропуск структурный.
# * `ArrTime`, `ArrDelay`, `ActualElapsedTime`, `AirTime` — около 2,2 %: соответствуют отменённым
#   и перенаправленным рейсам; ниже это проверяется группировкой по статусу.
# * `DepTime`, `DepDelay` — 2,00 %: у отменённых рейсов фактического отправления не было.
# * `TailNum` — 1,17 %: отсутствие идентификации борта, дефект полноты, распределён по перевозчикам.
# * `CRSElapsedTime` — 0,01 % (9 строк): плановая продолжительность неизвестна; требует проверки.

# %% [markdown]
# ## Шаг 6. Определение числа уникальных значений

# %%
unique_table = pd.DataFrame({
    "unique_count": df.nunique(dropna=True),
    "missing_count": df.isna().sum(),
}).sort_values("unique_count")

display(unique_table)

# %%
print("Авиакомпаний:", df["UniqueCarrier"].nunique())
print("Воздушных судов:", df["TailNum"].nunique())
print("Аэропортов отправления:", df["Origin"].nunique())
print("Аэропортов назначения:", df["Dest"].nunique())

airports = set(df["Origin"].dropna()) | set(df["Dest"].dropna())
print("Всего различных аэропортов:", len(airports))

# %% [markdown]
# Аэропортов отправления 297, назначения 299, а всего различных — 300. Следовательно, три аэропорта
# встречаются только в одной роли; это проверяется в индивидуальном задании (вариант 2).

# %% [markdown]
# ## Шаг 7. Создание признака маршрута

# %%
df["Route"] = df["Origin"].astype("string") + "-" + df["Dest"].astype("string")
print("Число направленных маршрутов:", df["Route"].nunique())

origin_text = df["Origin"].astype("string")
dest_text = df["Dest"].astype("string")
df["AirportPair"] = np.where(
    origin_text <= dest_text,
    origin_text + "-" + dest_text,
    dest_text + "-" + origin_text,
)
print("Число ненаправленных пар аэропортов:", pd.Series(df["AirportPair"]).nunique())

# %% [markdown]
# ## Шаг 8. Частотный анализ категориальных признаков

# %%
display(df["UniqueCarrier"].value_counts(dropna=False).head(20))
display(df["Origin"].value_counts(dropna=False).head(20))
display(df["Dest"].value_counts(dropna=False).head(20))
display(df["Route"].value_counts(dropna=False).head(20))

# %%
carrier_share = (
    df["UniqueCarrier"].value_counts(normalize=True, dropna=False).mul(100).round(2)
)
display(carrier_share)

# %% [markdown]
# ## Шаг 9. Первичная описательная статистика

# %%
numeric_summary = df.describe().T
display(numeric_summary.round(2))

# %% [markdown]
# Критическая оценка статистик: среднее расстояние (805 миль) содержательно; среднее `FlightNum`
# смысла не имеет, это идентификатор; среднее `Cancelled` = 0,0202 есть доля отменённых рейсов;
# среднее `DayOfWeek` (около 4) малоинформативно, так как шкала номинальная; `DepTime` и `ArrTime`
# — не количества, а коды HHMM, поэтому их средние и процентили не интерпретируются.

# %% [markdown]
# ## Шаг 10. Анализ статусов рейсов

# %%
status_table = pd.crosstab(df["Cancelled"], df["Diverted"], margins=True)
display(status_table)

cancelled_share = df["Cancelled"].mean() * 100
diverted_share = df["Diverted"].mean() * 100
print(f"Доля отменённых рейсов: {cancelled_share:.2f}%")
print(f"Доля перенаправленных рейсов: {diverted_share:.2f}%")

# %% [markdown]
# ## Шаг 11. Исследование пропусков в зависимости от статуса

# %%
fields_for_missing_analysis = [
    "DepTime", "ArrTime", "ActualElapsedTime", "AirTime",
    "ArrDelay", "DepDelay", "TaxiIn", "TaxiOut", "CancellationCode",
]

missing_by_status = (
    df.groupby(["Cancelled", "Diverted"])[fields_for_missing_analysis]
      .agg(lambda column: column.isna().mean() * 100)
      .round(2)
)
display(missing_by_status)

# %% [markdown]
# Структура пропусков объясняется статусом рейса, но не сводится к нему целиком. У всех 1 411
# отменённых рейсов отсутствуют `ArrTime`, `ActualElapsedTime`, `AirTime` и `ArrDelay`, однако у 12
# из них зафиксированы `DepTime` и `DepDelay`, а у 5 — `TaxiOut`: отправление состоялось, а рейс
# отменён до взлёта. У перенаправленных рейсов отсутствуют `AirTime` и `ActualElapsedTime` (все 171),
# `ArrTime` и `TaxiIn` — у 145 из 171. Отсюда итоговые числа: `ArrTime` 1 556 = 1 411 + 145,
# `ArrDelay` 1 582 = 1 411 + 171, `DepTime` 1 399 = 1 411 − 12. Ни один пропуск в фактических полях
# не встречается у нормально выполненных рейсов, то есть дефектов полноты в этих полях нет.

# %% [markdown]
# ## Шаг 12. Проверка возможного составного ключа

# %%
possible_key = [
    "Year", "Month", "DayofMonth", "UniqueCarrier",
    "FlightNum", "Origin", "Dest", "CRSDepTime",
]

duplicate_key_count = df.duplicated(subset=possible_key, keep=False).sum()
print("Строк, повторяющихся по возможному составному ключу:", duplicate_key_count)

duplicate_examples = (
    df.loc[df.duplicated(subset=possible_key, keep=False)]
      .sort_values(possible_key)
)
display(duplicate_examples.head(30))

# %%
full_duplicate_count = df.duplicated(keep=False).sum()
print("Строк, входящих в полные дубликаты:", full_duplicate_count)

# %% [markdown]
# Повторов по составному ключу нет, полных дубликатов нет. Это не доказывает, что ключ корректен:
# отсутствие дубликатов может быть следствием предварительной очистки выборки. Проверка мощности
# ключа выполнена в работе № 3 повторно на преобразованном наборе.

# %% [markdown]
# ## 6. Составление паспорта набора данных

# %%
field_meta = {
    "Year": ("календарный", "год", "до рейса", "Год выполнения рейса"),
    "Month": ("календарный", "месяц 1–12", "до рейса", "Месяц выполнения"),
    "DayofMonth": ("календарный", "день 1–31", "до рейса", "День месяца"),
    "DayOfWeek": ("календарный", "1–7, 1 — понедельник", "до рейса", "День недели"),
    "DepTime": ("фактическое время", "HHMM", "после отправления", "Код времени, не количество"),
    "CRSDepTime": ("плановое время", "HHMM", "до рейса", "По расписанию, локальное время"),
    "ArrTime": ("фактическое время", "HHMM", "после прибытия", "Может относиться к следующим суткам"),
    "CRSArrTime": ("плановое время", "HHMM", "до рейса", "По расписанию, локальное время"),
    "UniqueCarrier": ("идентификационный", "код IATA", "до рейса", "Перевозчик"),
    "FlightNum": ("идентификационный", "номер", "до рейса", "Не количественный признак"),
    "TailNum": ("идентификационный", "регистрационный номер", "до рейса", "Борт; 1,17 % пропусков"),
    "ActualElapsedTime": ("фактическая продолжительность", "мин", "после прибытия", "Включает руление"),
    "CRSElapsedTime": ("плановая продолжительность", "мин", "до рейса", "Есть 9 пропусков и 1 отрицательное значение"),
    "AirTime": ("фактическая продолжительность", "мин", "после прибытия", "Только время в воздухе"),
    "ArrDelay": ("результативный", "мин", "после прибытия", "Отрицательное — раннее прибытие"),
    "DepDelay": ("результативный", "мин", "после отправления", "Отрицательное — ранний вылет"),
    "Origin": ("идентификационный", "код IATA", "до рейса", "Аэропорт отправления"),
    "Dest": ("идентификационный", "код IATA", "до рейса", "Аэропорт назначения"),
    "Distance": ("плановый", "мили", "до рейса", "Расстояние по маршруту"),
    "TaxiIn": ("фактическая продолжительность", "мин", "после прибытия", "Руление после посадки"),
    "TaxiOut": ("фактическая продолжительность", "мин", "после отправления", "Руление перед взлётом"),
    "Cancelled": ("результативный", "0/1", "после отмены", "Признак отмены"),
    "CancellationCode": ("результативный", "A/B/C", "после отмены", "Только у отменённых"),
    "Diverted": ("результативный", "0/1", "после прибытия", "Признак перенаправления"),
    "CarrierDelay": ("результативный", "мин", "после прибытия", "Только при ArrDelay ≥ 15"),
    "WeatherDelay": ("результативный", "мин", "после прибытия", "Только при ArrDelay ≥ 15"),
    "NASDelay": ("результативный", "мин", "после прибытия", "Только при ArrDelay ≥ 15"),
    "SecurityDelay": ("результативный", "мин", "после прибытия", "Только при ArrDelay ≥ 15"),
    "LateAircraftDelay": ("результативный", "мин", "после прибытия", "Только при ArrDelay ≥ 15"),
}

passport = pd.DataFrame([
    {
        "Поле": name,
        "Содержательный тип": field_meta[name][0],
        "Программный тип": str(df[name].dtype),
        "Единица измерения": field_meta[name][1],
        "Момент доступности": field_meta[name][2],
        "Пропуски, %": round(df[name].isna().mean() * 100, 2),
        "Комментарий": field_meta[name][3],
    }
    for name in df.columns
    if name in field_meta
])

display(passport)

passport.to_csv(REPORTS_DIR / "work_01_passport.csv", index=False)
print("Паспорт сохранён: reports/work_01_passport.csv")
print("Полный паспорт содержит все 29 полей; колонка «Момент доступности» заполнена для каждого поля.")

# %% [markdown]
# ### 6.1. Общая информация
#
# | Параметр | Значение |
# |---|---|
# | Название набора | `flights_2008.csv` (учебная выборка) |
# | Источник | данные о выполнении рейсов авиакомпаний США (структура BTS On-Time Performance) |
# | Период | 01.01.2008–31.12.2008, 366 дней |
# | Строк | 70 000 |
# | Столбцов | 29 исходных + 2 производных (`Route`, `AirportPair`) |
# | Объём в памяти | около 29 Мбайт |
# | Формат | CSV, разделитель — запятая, кодировка UTF-8, десятичная точка |
# | Единица наблюдения | один запланированный рейс в конкретную дату |

# %% [markdown]
# ### 6.3. Ограничения набора
#
# * нет метеорологических измерений — погода присутствует только как категория причины задержки;
# * нет пассажирской загрузки, поэтому нельзя оценить число затронутых пассажиров;
# * нет характеристик воздушного судна (тип, вместимость, возраст);
# * нет данных о техническом состоянии и об экипаже;
# * время задано в локальном времени аэропортов, часовые пояса не указаны;
# * причины задержки публикуются только для задержек не менее 15 минут, то есть покрытие смещено;
# * набор является выборкой, а не полным годом, поэтому частоты и доли — оценки, а не точные итоги;
# * причинно-следственные выводы по таким данным невозможны без дополнительных источников.

# %% [markdown]
# ## 7. Индивидуальное задание. Вариант 2. Аэропорты

# %%
top_origin = df["Origin"].value_counts().head(20)
top_origin_table = pd.DataFrame({
    "departures": top_origin,
    "share_percent": (top_origin / len(df) * 100).round(2),
})
display(top_origin_table)

# %%
departures = df["Origin"].value_counts().rename("departures")
arrivals = df["Dest"].value_counts().rename("arrivals")
role_table = (
    pd.concat([departures, arrivals], axis=1)
      .fillna(0)
      .astype(int)
)
role_table["difference"] = role_table["departures"] - role_table["arrivals"]
role_table["total"] = role_table["departures"] + role_table["arrivals"]
role_table["share_percent"] = (role_table["departures"] / len(df) * 100).round(2)

display(role_table.sort_values("total", ascending=False).head(20))

only_origin = role_table.loc[role_table["arrivals"] == 0].index.tolist()
only_dest = role_table.loc[role_table["departures"] == 0].index.tolist()
print("Аэропорты только как Origin:", only_origin)
print("Аэропорты только как Dest:", only_dest)

# %%
top_airports = role_table.sort_values("total", ascending=False).head(20).index
completeness = (
    df.assign(airport=df["Origin"])
      .loc[lambda d: d["airport"].isin(top_airports)]
      .groupby("airport")
      .agg(
          flights=("airport", "size"),
          dep_delay_missing=("DepDelay", lambda s: s.isna().mean() * 100),
          arr_delay_missing=("ArrDelay", lambda s: s.isna().mean() * 100),
          tail_missing=("TailNum", lambda s: s.isna().mean() * 100),
      )
      .round(2)
      .sort_values("flights", ascending=False)
)
display(completeness)

# %%
fig, ax = plt.subplots(figsize=(11, 5))
top_origin.sort_values().plot.barh(ax=ax, color="steelblue")
ax.set_title("20 крупнейших аэропортов отправления")
ax.set_xlabel("Число рейсов, шт.")
ax.set_ylabel("Аэропорт")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "work_01_top_origins.png", dpi=150)
plt.show()

# %% [markdown]
# **Результаты варианта 2.** Крупнейший аэропорт отправления — ATL (4134 рейса, 5,9 % выборки),
# далее ORD, DFW, DEN, LAX. Число отправлений и прибытий по аэропортам различается: выборка
# не сбалансирована по направлениям, поэтому аэропорт может быть заметно «отправным» или
# «прибывающим». Аэропорты, встречающиеся только в одной роли, немногочисленны; они относятся к
# малым аэропортам с редкими рейсами, и по ним нельзя делать выводы о регулярности.
# Полнота данных по крупнейшим аэропортам высокая: пропуски `DepDelay` и `ArrDelay` не превышают
# долю отменённых и перенаправленных рейсов, пропуски `TailNum` — единицы процентов.

# %% [markdown]
# ## Выводы по работе № 1

# %%
summary = pd.Series({
    "Строк": f"{n_rows}",
    "Столбцов (исходных)": f"{n_columns}",
    "Период": "01.01.2008–31.12.2008",
    "Дней с рейсами": f"{pd.to_datetime(df[['Year', 'Month', 'DayofMonth']].rename(columns={'Year': 'year', 'Month': 'month', 'DayofMonth': 'day'})).nunique()}",
    "Перевозчиков": f"{df['UniqueCarrier'].nunique()}",
    "Бортов": f"{df['TailNum'].nunique()}",
    "Аэропортов": f"{len(airports)}",
    "Направленных маршрутов": f"{df['Route'].nunique()}",
    "Отменено, %": f"{cancelled_share:.2f}",
    "Перенаправлено, %": f"{diverted_share:.2f}",
    "Строк без ключевых дубликатов": f"{n_rows - duplicate_key_count}",
    "Объём, Мбайт": f"{memory_mb:.1f}",
})
display(summary.to_frame("Значение"))

# %% [markdown]
# 1. Единица наблюдения — рейс в конкретную дату; `FlightNum` идентификатором не является, так как
#    повторяется в разные дни и у разных маршрутов.
# 2. Структурная целостность подтверждена: все 29 обязательных полей присутствуют, даты и типы
#    согласованы. Это характеристика структуры, а не содержательной корректности значений.
# 3. Пропуски в фактических полях (около 2 %) объясняются статусом рейса: это структурные пропуски
#    у отменённых и перенаправленных рейсов, а не дефекты регистрации. Исключение — 12 отменённых
#    рейсов с записанным фактическим отправлением: отмена произошла после выезда со стоянки.
# 4. Пропуски `CancellationCode` (97,98 %) и категорий причин задержки (78,21 %) закономерны и не
#    являются признаком низкого качества.
# 5. `TailNum` отсутствует в 1,17 % строк — основной дефект полноты идентификационных признаков;
#    для анализа оборота бортов такие строки теряются. Это дефект полноты, а не корректности значений.
# 6. Составной ключ (дата, перевозчик, номер рейса, аэропорты, плановое время) не даёт повторов,
#    но это не доказывает его единственность в полном наборе.
# 7. Среднее и процентили по `DepTime`, `ArrTime`, `FlightNum`, `DayOfWeek` не имеют
#    эксплуатационного смысла; описательные статистики применимы только к расстоянию,
#    продолжительностям и задержкам.
# 8. Выборка содержит 70 000 рейсов, а не полный год, поэтому все доли являются оценками.
# 9. Содержательная корректность проверяется отдельно: одна строка (`CRSElapsedTime = −140` мин,
#    рейс HA 165) нарушает предметный диапазон. Это ошибка значения, а не полноты; она не ловится
#    балансовыми тождествами и разбирается в работе № 3.
# 10. Для дальнейшего анализа пригодны все строки; разделение по статусу и исключение критической
#     ошибки выполняются в работе № 3.
