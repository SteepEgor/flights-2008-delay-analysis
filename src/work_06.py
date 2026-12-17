# %% [markdown]
# # Компьютерная работа № 6. Прогнозирование значительной задержки прибытия по признакам, известным до отправления
#
# **Цель работы** — освоить постановку задачи бинарной классификации, подготовить признаки без утечки
# информации, построить базовые модели прогнозирования и оценить их качество на более позднем периоде.
#
# **Момент прогнозирования:** до отправления рейса, когда известно только плановое расписание
# (перевозчик, аэропорты, календарная дата, плановое время отправления, расстояние, плановая
# продолжительность). Фактические времена, задержки, причины, статусы отмен/перенаправлений и флаги
# качества как признаки запрещены.
#
# **Целевая переменная:** `TargetDelayed15 = 1`, если `ArrDelay ≥ 15` мин, иначе 0.
# **Совокупность:** выполненные неперенаправленные рейсы с известной задержкой (68 417 строк).
# Модель прогнозирует условную вероятность задержки при условии, что рейс выполнен без перенаправления.
#
# **Временное разделение:** январь–август — обучение, сентябрь–октябрь — валидация,
# ноябрь–декабрь — тест. Модель и порог выбираются только на валидации; тест используется один раз.
#
# **Индивидуальное задание** — вариант 2 «Сложность дерева решений».
# Дополнительно выполнено задание повышенной сложности: расширяющееся временное окно.

# %%
from pathlib import Path
import json
import platform
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
from IPython.display import display

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, precision_recall_curve,
)
from sklearn.calibration import calibration_curve

RANDOM_STATE = 42

BASE = Path.cwd()
if not (BASE / "data").is_dir():
    BASE = BASE.parent

PROCESSED_DIR = BASE / "data" / "processed"
REPORT_DIR = BASE / "reports"
FIGURE_DIR = BASE / "figures"
MODEL_DIR = BASE / "models"
for directory in (REPORT_DIR, FIGURE_DIR, MODEL_DIR):
    directory.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 170)
plt.rcParams["figure.figsize"] = (11, 5)
plt.rcParams["font.size"] = 11
plt.rcParams["axes.grid"] = True


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=160, bbox_inches="tight")
    plt.show()


print("Python:", platform.python_version())
print("pandas:", pd.__version__)
print("scikit-learn:", sklearn.__version__)
print("joblib:", joblib.__version__)


# %% [markdown]
# ## Шаг 1–2. Загрузка и контроль исходной выборки

# %%
source_df = pd.read_parquet(PROCESSED_DIR / "flights_2008_delay_analysis.parquet")

required_columns = {
    "FlightDate", "UniqueCarrier", "Origin", "Dest",
    "CRSDepTime_Minutes", "Distance", "CRSElapsedTime",
    "ArrDelay", "Cancelled", "Diverted",
}
missing_columns = required_columns - set(source_df.columns)
if missing_columns:
    raise ValueError(f"Отсутствуют поля: {sorted(missing_columns)}")

source_df = source_df.reset_index(drop=True)
source_df["SourceRowID"] = np.arange(len(source_df))
source_df["FlightDate"] = pd.to_datetime(source_df["FlightDate"], errors="coerce")
for column in ["ArrDelay", "CRSDepTime_Minutes", "Distance", "CRSElapsedTime"]:
    source_df[column] = pd.to_numeric(source_df[column], errors="coerce")

finite_target = np.isfinite(source_df["ArrDelay"])
eligible_mask = (
    source_df["Cancelled"].eq(0)
    & source_df["Diverted"].eq(0)
    & finite_target
    & source_df["FlightDate"].notna()
)
model_df = source_df.loc[eligible_mask].copy()
if model_df.empty:
    raise ValueError("После отбора не осталось наблюдений.")

model_df["TargetDelayed15"] = (model_df["ArrDelay"] >= 15).astype("int8")

print("Исходных строк:", len(source_df))
print("Строк для моделирования:", len(model_df))
print("Дополнительно исключено:", int((~eligible_mask).sum()))
print("Доля положительного класса, %:", round(model_df["TargetDelayed15"].mean() * 100, 2))
print("Период моделирования:", model_df["FlightDate"].min().date(), "—", model_df["FlightDate"].max().date())
del source_df


# %% [markdown]
# ## Шаг 3. Формирование разрешённых признаков
#
# Признаки доступны до отправления: расстояние, плановая продолжительность, циклические синус и
# косинус планового часа отправления, перевозчик, аэропорты отправления и назначения, месяц и день
# недели. Все запрещённые поля перечислены в `forbidden_features` и проверяются на отсутствие в
# списке признаков.

# %%
model_df["Month"] = model_df["FlightDate"].dt.month
model_df["DayOfWeek"] = model_df["FlightDate"].dt.day_of_week + 1

valid_minutes = (
    model_df["CRSDepTime_Minutes"].between(0, 1439)
    & np.isfinite(model_df["CRSDepTime_Minutes"])
)
departure_minutes = model_df["CRSDepTime_Minutes"].where(valid_minutes)
model_df["DepartureHourSin"] = np.sin(2 * np.pi * departure_minutes / 1440)
model_df["DepartureHourCos"] = np.cos(2 * np.pi * departure_minutes / 1440)

numeric_features = ["Distance", "CRSElapsedTime", "DepartureHourSin", "DepartureHourCos"]
categorical_features = ["UniqueCarrier", "Origin", "Dest", "Month", "DayOfWeek"]
feature_columns = numeric_features + categorical_features

for column in numeric_features:
    model_df[column] = (
        pd.to_numeric(model_df[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    )
for column in ["Distance", "CRSElapsedTime"]:
    model_df.loc[model_df[column] <= 0, column] = np.nan
for column in categorical_features:
    text = (
        model_df[column].astype("string").str.strip().replace("", pd.NA)
    )
    model_df[column] = text.astype(object).where(text.notna(), np.nan)

forbidden_features = {
    "ArrDelay", "DepDelay", "DepTime", "ArrTime", "ActualElapsedTime", "AirTime",
    "TaxiIn", "TaxiOut", "Cancelled", "Diverted", "CancellationCode",
    "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay",
    "ArrivalStatus", "DepartureStatus", "DelayChange", "DelayChangeDuringFlight",
    "RecoveredMinutes", "HasCriticalError", "HasQualityWarning", "TargetDelayed15",
    "SourceRowID",
}
leakage_columns = set(feature_columns) & forbidden_features
if leakage_columns:
    raise ValueError(f"Обнаружены запрещённые признаки: {leakage_columns}")

display(model_df[feature_columns + ["TargetDelayed15"]].head())
print("Числовые признаки:", numeric_features)
print("Категориальные признаки:", categorical_features)
print("Запрещённые признаки отсутствуют в feature_columns: True")


# %% [markdown]
# ## Шаг 4. Временное разделение

# %%
train_start = pd.Timestamp("2008-01-01")
valid_start = pd.Timestamp("2008-09-01")
test_start = pd.Timestamp("2008-11-01")
period_end = pd.Timestamp("2009-01-01")

train_full = model_df.loc[
    (model_df["FlightDate"] >= train_start) & (model_df["FlightDate"] < valid_start)
].copy()
valid_full = model_df.loc[
    (model_df["FlightDate"] >= valid_start) & (model_df["FlightDate"] < test_start)
].copy()
test_full = model_df.loc[
    (model_df["FlightDate"] >= test_start) & (model_df["FlightDate"] < period_end)
].copy()

outside_period_count = len(model_df) - len(train_full) - len(valid_full) - len(test_full)
print("Строк вне заданного периода:", outside_period_count)
for name, frame in [("train", train_full), ("validation", valid_full), ("test", test_full)]:
    if frame.empty:
        raise ValueError(f"Выборка {name} пуста. Проверьте календарный охват исходного файла.")
    if frame["TargetDelayed15"].nunique() < 2:
        raise ValueError(f"В выборке {name} отсутствует один из классов.")
assert train_full["FlightDate"].max() < valid_full["FlightDate"].min()
assert valid_full["FlightDate"].max() < test_full["FlightDate"].min()
print("Перекрытия периодов отсутствуют: True")


# %% [markdown]
# ## Шаг 5. Ограничение вычислительного объёма
#
# Лимиты 200 000 / 100 000 / 100 000 строк больше доступных объёмов (около 45–46 тыс. в обучении и
# 10–11 тыс. в валидации и тесте), поэтому используются все строки периодов без дополнительной
# случайной выборки. Функция `sample_period` оставлена для воспроизводимости схемы.

# %%
TRAIN_LIMIT = 200_000
VALID_LIMIT = 100_000
TEST_LIMIT = 100_000


def sample_period(frame, limit, random_state):
    if limit is None or len(frame) <= limit:
        return frame.copy()
    return frame.sample(n=limit, random_state=random_state).sort_values(["FlightDate", "SourceRowID"]).copy()


train_df = sample_period(train_full, TRAIN_LIMIT, RANDOM_STATE)
valid_df = sample_period(valid_full, VALID_LIMIT, RANDOM_STATE + 1)
test_df = sample_period(test_full, TEST_LIMIT, RANDOM_STATE + 2)

split_rows = []
for name, full, used in [("train", train_full, train_df), ("validation", valid_full, valid_df), ("test", test_full, test_df)]:
    if used["TargetDelayed15"].nunique() < 2:
        raise ValueError(f"После выборки в {name} отсутствует один из классов.")
    split_rows.append({
        "split": name,
        "n_available": len(full),
        "n_used": len(used),
        "date_min": used["FlightDate"].min().strftime("%Y-%m-%d"),
        "date_max": used["FlightDate"].max().strftime("%Y-%m-%d"),
        "positive_percent_available": full["TargetDelayed15"].mean() * 100,
        "positive_percent_used": used["TargetDelayed15"].mean() * 100,
    })
split_summary = pd.DataFrame(split_rows)
display(split_summary.round(2))
split_summary.to_csv(REPORT_DIR / "work_06_split_summary.csv", index=False)
del train_full, valid_full, test_full, model_df


# %% [markdown]
# ## Шаг 6. Подготовка матриц признаков и целевой переменной

# %%
X_train = train_df[feature_columns].copy()
y_train = train_df["TargetDelayed15"].copy()
X_valid = valid_df[feature_columns].copy()
y_valid = valid_df["TargetDelayed15"].copy()
X_test = test_df[feature_columns].copy()
y_test = test_df["TargetDelayed15"].copy()

empty_train_numeric = [c for c in numeric_features if X_train[c].notna().sum() == 0]
if empty_train_numeric:
    raise ValueError(f"В обучении полностью отсутствуют числовые признаки: {empty_train_numeric}")

missing_report = pd.DataFrame({
    "train_missing_percent": X_train.isna().mean() * 100,
    "valid_missing_percent": X_valid.isna().mean() * 100,
    "test_missing_percent": X_test.isna().mean() * 100,
})
display(missing_report.round(2))
missing_report.to_csv(REPORT_DIR / "work_06_feature_missingness.csv")


# %% [markdown]
# ## Шаг 7. Создание преобразователя и моделей
#
# Для каждой модели создаётся собственный преобразователь. Числовые пропуски заполняются медианой
# обучающей выборки и масштабируются; категориальные — заменяются категорией `__MISSING__` и
# кодируются one-hot (`handle_unknown="ignore"`).

# %%
def make_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


models = {
    "dummy_prior": Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", DummyClassifier(strategy="prior")),
    ]),
    "logistic_regression": Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", LogisticRegression(solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)),
    ]),
    "decision_tree": Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", DecisionTreeClassifier(max_depth=6, min_samples_leaf=200, random_state=RANDOM_STATE)),
    ]),
}


# %% [markdown]
# ## Шаг 8. Функция оценки качества и обучение

# %%
def evaluate_probabilities(y_true, probabilities, threshold=0.5):
    y_array = np.asarray(y_true, dtype=int)
    p_array = np.asarray(probabilities, dtype=float)
    predictions = (p_array >= threshold).astype(int)
    if len(y_array) != len(p_array):
        raise ValueError("Длины целевой переменной и прогнозов различаются.")
    if not np.isfinite(p_array).all():
        raise ValueError("Прогнозы содержат NaN или бесконечность.")
    if ((p_array < 0) | (p_array > 1)).any():
        raise ValueError("Вероятности должны находиться в [0, 1].")
    has_two_classes = np.unique(y_array).size == 2
    return {
        "n": len(y_array),
        "positive_percent": y_array.mean() * 100,
        "threshold": threshold,
        "predicted_positive_percent": predictions.mean() * 100,
        "accuracy": accuracy_score(y_array, predictions),
        "precision": precision_score(y_array, predictions, zero_division=0),
        "recall": recall_score(y_array, predictions, zero_division=0),
        "f1": f1_score(y_array, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_array, p_array) if has_two_classes else np.nan,
        "average_precision": average_precision_score(y_array, p_array) if has_two_classes else np.nan,
        "brier_score": brier_score_loss(y_array, p_array),
    }


validation_probabilities = {}
validation_rows = []
for name, model in models.items():
    print("Обучение:", name)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_valid)[:, 1]
    validation_probabilities[name] = probabilities
    metrics = evaluate_probabilities(y_valid, probabilities, threshold=0.5)
    validation_rows.append({"model": name, **metrics})

validation_table = pd.DataFrame(validation_rows)
display(validation_table.sort_values("average_precision", ascending=False).round(4))
validation_table.to_csv(REPORT_DIR / "work_06_validation_metrics.csv", index=False)


# %% [markdown]
# ## Шаг 9. Выбор обученной модели и порога на валидации
#
# Модель выбирается по максимальной Average Precision на валидации (при равенстве — меньший Brier
# score). Порог выбирается по максимальному F1 на той же валидации; при равенстве F1 берётся
# больший порог. Тестовая выборка на этом шаге не используется.

# %%
candidate_table = validation_table.loc[validation_table["model"] != "dummy_prior"].sort_values(
    ["average_precision", "brier_score", "model"], ascending=[False, True, True]
)
best_model_name = candidate_table.iloc[0]["model"]
best_model = models[best_model_name]
best_valid_probabilities = validation_probabilities[best_model_name]

threshold_grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
threshold_rows = []
for threshold in threshold_grid:
    metrics = evaluate_probabilities(y_valid, best_valid_probabilities, threshold=float(threshold))
    threshold_rows.append({
        "threshold": float(threshold),
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "predicted_positive_percent": metrics["predicted_positive_percent"],
    })
threshold_table = pd.DataFrame(threshold_rows)
best_threshold_row = threshold_table.sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]
selected_threshold = float(best_threshold_row["threshold"])

print("Выбранная модель:", best_model_name)
print("Выбранный порог:", selected_threshold)
display(best_threshold_row.to_frame("value"))
threshold_table.to_csv(REPORT_DIR / "work_06_validation_thresholds.csv", index=False)

plt.figure(figsize=(11, 5))
plt.plot(threshold_table["threshold"], threshold_table["precision"], label="Precision")
plt.plot(threshold_table["threshold"], threshold_table["recall"], label="Recall")
plt.plot(threshold_table["threshold"], threshold_table["f1"], label="F1")
plt.axvline(selected_threshold, color="black", linestyle="--", label="Выбранный порог")
plt.xlabel("Порог вероятности")
plt.ylabel("Значение метрики")
plt.title("Выбор порога на валидационной выборке")
plt.legend()
save_figure("work_06_validation_thresholds.png")


# %% [markdown]
# ## Шаг 10. Итоговая проверка на тестовой выборке

# %%
test_probabilities = best_model.predict_proba(X_test)[:, 1]
dummy_test_probabilities = models["dummy_prior"].predict_proba(X_test)[:, 1]

test_rows = []
for label, probabilities, threshold in [
    ("dummy_prior_t0.5", dummy_test_probabilities, 0.5),
    (best_model_name + "_t0.5", test_probabilities, 0.5),
    (best_model_name + "_selected_threshold", test_probabilities, selected_threshold),
]:
    test_rows.append({
        "model_configuration": label,
        **evaluate_probabilities(y_test, probabilities, threshold=threshold),
    })
test_table = pd.DataFrame(test_rows)
display(test_table.round(4))
test_table.to_csv(REPORT_DIR / "work_06_test_metrics.csv", index=False)

test_predictions = (test_probabilities >= selected_threshold).astype(int)
matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()
print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Задержка < 15 мин", "Задержка ≥ 15 мин"],
).plot(ax=ax, colorbar=False, values_format="d")
ax.set_title(f"Тестовая матрица ошибок, порог {selected_threshold:.2f}")
ax.set_xlabel("Прогноз модели")
ax.set_ylabel("Фактический класс")
save_figure("work_06_test_confusion_matrix.png")


# %% [markdown]
# ## Шаг 11. ROC-, precision–recall-кривые и проверка вероятностей

# %%
fpr, tpr, _ = roc_curve(y_test, test_probabilities)
precision_values, recall_values, _ = precision_recall_curve(y_test, test_probabilities)
test_prevalence = float(y_test.mean())

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(fpr, tpr, label=best_model_name)
axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Постоянный прогноз")
axes[0].set_title("ROC-кривая на тестовой выборке")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()

axes[1].plot(recall_values, precision_values, label=best_model_name)
axes[1].axhline(test_prevalence, linestyle="--", color="gray", label="Доля положительного класса")
axes[1].set_title("Precision–recall-кривая на тестовой выборке")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()
fig.tight_layout()
save_figure("work_06_test_roc_pr.png")

observed_fraction, mean_predicted_probability = calibration_curve(
    y_test, test_probabilities, n_bins=10, strategy="quantile"
)
plt.figure(figsize=(7, 6))
plt.plot(mean_predicted_probability, observed_fraction, marker="o", label="Модель")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Идеальное соответствие")
plt.xlabel("Средняя прогнозируемая вероятность в группе")
plt.ylabel("Наблюдаемая доля задержек в группе")
plt.title("Диагностический график калибровки на тесте")
plt.legend()
save_figure("work_06_test_calibration.png")


# %% [markdown]
# ## Шаг 12. Анализ ошибок по группам

# %%
prediction_report = test_df[
    ["SourceRowID", "FlightDate", "UniqueCarrier", "Origin", "Dest", "TargetDelayed15"]
].copy()
prediction_report["PredictedProbability"] = test_probabilities
prediction_report["PredictedClass"] = test_predictions
prediction_report["IsError"] = prediction_report["PredictedClass"] != prediction_report["TargetDelayed15"]
prediction_report["MonthNumber"] = prediction_report["FlightDate"].dt.month

group_error_rows = []
for group_type, column in [("month", "MonthNumber"), ("carrier", "UniqueCarrier"), ("origin", "Origin")]:
    for group_value, group in prediction_report.groupby(column, dropna=False, observed=True):
        if len(group) < 500:
            continue
        group_metrics = evaluate_probabilities(
            group["TargetDelayed15"], group["PredictedProbability"], threshold=selected_threshold
        )
        group_error_rows.append({
            "group_type": group_type,
            "group_value": str(group_value),
            **group_metrics,
        })
group_error_table = pd.DataFrame(group_error_rows)
display(group_error_table.round(4))
prediction_report.to_csv(REPORT_DIR / "work_06_test_predictions.csv", index=False)
group_error_table.to_csv(REPORT_DIR / "work_06_test_group_metrics.csv", index=False)


# %% [markdown]
# ## Шаг 13. Диагностика категорий, отсутствовавших в обучении

# %%
unseen_rows = []
for column in categorical_features:
    known_categories = set(X_train[column].dropna().unique())
    for split_name, frame in [("validation", X_valid), ("test", X_test)]:
        nonmissing = frame[column].notna()
        unseen = nonmissing & ~frame[column].isin(known_categories)
        unseen_rows.append({
            "feature": column,
            "split": split_name,
            "unseen_rows": int(unseen.sum()),
            "unseen_percent": float(unseen.mean() * 100),
            "unseen_values": ", ".join(
                sorted(frame.loc[unseen, column].astype(str).unique().tolist())
            ),
        })
unseen_table = pd.DataFrame(unseen_rows)
display(unseen_table.round(2))
unseen_table.to_csv(REPORT_DIR / "work_06_unseen_categories.csv", index=False)


# %% [markdown]
# ## Индивидуальное задание. Вариант 2. Сложность дерева решений
#
# Сравниваются глубины 3, 6 и 10 при одинаковом `min_samples_leaf = 200`. Критерий выбора задан
# заранее: максимальная Average Precision на валидации (при равенстве — меньший Brier score, затем
# меньшая глубина). Для выбранной глубины выполняется единственная тестовая проверка.

# %%
variant_rows = []
for depth in [3, 6, 10]:
    variant_model = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth, min_samples_leaf=200, random_state=RANDOM_STATE
        )),
    ])
    variant_model.fit(X_train, y_train)
    train_prob = variant_model.predict_proba(X_train)[:, 1]
    valid_prob = variant_model.predict_proba(X_valid)[:, 1]
    train_metrics = evaluate_probabilities(y_train, train_prob, threshold=0.5)
    valid_metrics = evaluate_probabilities(y_valid, valid_prob, threshold=0.5)
    variant_rows.append({
        "max_depth": depth,
        "min_samples_leaf": 200,
        "train_average_precision": train_metrics["average_precision"],
        "train_roc_auc": train_metrics["roc_auc"],
        "train_brier_score": train_metrics["brier_score"],
        "valid_average_precision": valid_metrics["average_precision"],
        "valid_roc_auc": valid_metrics["roc_auc"],
        "valid_brier_score": valid_metrics["brier_score"],
        "valid_f1_t05": valid_metrics["f1"],
        "valid_precision_t05": valid_metrics["precision"],
        "valid_recall_t05": valid_metrics["recall"],
    })
variant_table = pd.DataFrame(variant_rows)
display(variant_table.round(4))
variant_table.to_csv(REPORT_DIR / "work_06_variant_tree_depth.csv", index=False)

selected_depth = int(
    variant_table.sort_values(
        ["valid_average_precision", "valid_brier_score", "max_depth"],
        ascending=[False, True, True],
    ).iloc[0]["max_depth"]
)
selected_tree_model = Pipeline([
    ("preprocessor", make_preprocessor()),
    ("classifier", DecisionTreeClassifier(
        max_depth=selected_depth, min_samples_leaf=200, random_state=RANDOM_STATE
    )),
])
selected_tree_model.fit(X_train, y_train)
selected_tree_valid_prob = selected_tree_model.predict_proba(X_valid)[:, 1]
selected_tree_test_prob = selected_tree_model.predict_proba(X_test)[:, 1]

tree_threshold_rows = []
for threshold in threshold_grid:
    tree_metrics = evaluate_probabilities(y_valid, selected_tree_valid_prob, threshold=float(threshold))
    tree_threshold_rows.append({
        "threshold": float(threshold),
        "precision": tree_metrics["precision"],
        "recall": tree_metrics["recall"],
        "f1": tree_metrics["f1"],
    })
tree_threshold_table = pd.DataFrame(tree_threshold_rows)
tree_threshold = float(
    tree_threshold_table.sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]["threshold"]
)
selected_tree_test_metrics = evaluate_probabilities(y_test, selected_tree_test_prob, threshold=tree_threshold)
variant_test_table = pd.DataFrame([{
    "max_depth": selected_depth,
    "threshold_from_validation_f1": tree_threshold,
    **selected_tree_test_metrics,
}])
display(variant_test_table.round(4))
variant_test_table.to_csv(REPORT_DIR / "work_06_variant_tree_test.csv", index=False)
print("Выбранная по валидации глубина дерева:", selected_depth)
print("Порог дерева по максимальному F1 на валидации:", tree_threshold)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(variant_table["max_depth"], variant_table["train_average_precision"],
        marker="o", label="Train AP")
ax.plot(variant_table["max_depth"], variant_table["valid_average_precision"],
        marker="s", label="Validation AP")
ax.set_title("Сложность дерева решений: Average Precision на обучении и валидации")
ax.set_xlabel("max_depth")
ax.set_ylabel("Average Precision")
ax.set_xticks(variant_table["max_depth"])
ax.legend()
save_figure("work_06_variant_tree_depth.png")


# %% [markdown]
# ## Дополнительное задание. Последовательная временная проверка (expanding window)
#
# Для четырёх последовательных циклов обучается заново весь `Pipeline` логистической регрессии:
# январь–апрель → май, январь–май → июнь, январь–июнь → июль, январь–июль → август.

# %%
expanding_source = pd.concat([train_df, valid_df, test_df], ignore_index=True)
expanding_rows = []
for train_end_month, check_month in [(4, 5), (5, 6), (6, 7), (7, 8)]:
    exp_train = expanding_source.loc[
        expanding_source["FlightDate"].dt.month <= train_end_month
    ]
    exp_check = expanding_source.loc[expanding_source["FlightDate"].dt.month == check_month]
    exp_model = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", LogisticRegression(solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)),
    ])
    exp_model.fit(exp_train[feature_columns], exp_train["TargetDelayed15"])
    exp_prob = exp_model.predict_proba(exp_check[feature_columns])[:, 1]
    exp_metrics = evaluate_probabilities(exp_check["TargetDelayed15"], exp_prob, threshold=0.5)
    expanding_rows.append({
        "train_months": f"1–{train_end_month}",
        "check_month": check_month,
        "n_train": len(exp_train),
        "n_check": len(exp_check),
        **exp_metrics,
    })
expanding_table = pd.DataFrame(expanding_rows)
display(expanding_table.round(4))
expanding_table.to_csv(REPORT_DIR / "work_06_expanding_window.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(expanding_table["check_month"], expanding_table["average_precision"], marker="o", label="AP")
axes[0].plot(expanding_table["check_month"], expanding_table["roc_auc"], marker="s", label="ROC-AUC")
axes[0].set_title("Расширяющееся окно: AP и ROC-AUC")
axes[0].set_xlabel("Проверочный месяц")
axes[0].set_ylabel("Метрика")
axes[0].set_xticks(expanding_table["check_month"])
axes[0].legend()
axes[1].plot(expanding_table["check_month"], expanding_table["positive_percent"],
             marker="o", color="darkorange", label="Доля положительного класса")
axes[1].set_title("Расширяющееся окно: доля задержек ≥ 15 мин")
axes[1].set_xlabel("Проверочный месяц")
axes[1].set_ylabel("Доля рейсов, %")
axes[1].set_xticks(expanding_table["check_month"])
axes[1].legend()
fig.tight_layout()
save_figure("work_06_expanding_window.png")


# %% [markdown]
# ## Шаг 14. Сохранение модели и паспорта эксперимента

# %%
model_path = MODEL_DIR / "work_06_delayed15_model.joblib"
metadata_path = MODEL_DIR / "work_06_delayed15_metadata.json"

joblib.dump(best_model, model_path)

metadata = {
    "task": "conditional_arrival_delay_ge_15",
    "target_definition": "1 if ArrDelay >= 15; otherwise 0",
    "population": "Completed non-diverted flights with known arrival delay; inherits selection rules of works 3 and 4",
    "prediction_moment": "Before departure, using scheduled information only",
    "source_file": "flights_2008_delay_analysis.parquet",
    "model_name": best_model_name,
    "threshold": selected_threshold,
    "model_selection_metric": "validation_average_precision",
    "threshold_selection_metric": "validation_f1",
    "feature_columns": feature_columns,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "train_period": ["2008-01-01", "2008-08-31"],
    "validation_period": ["2008-09-01", "2008-10-31"],
    "test_period": ["2008-11-01", "2008-12-31"],
    "sample_limits": {"train": TRAIN_LIMIT, "validation": VALID_LIMIT, "test": TEST_LIMIT},
    "sample_sizes": {"train": len(train_df), "validation": len(valid_df), "test": len(test_df)},
    "positive_percent": {
        "train": round(float(y_train.mean() * 100), 2),
        "validation": round(float(y_valid.mean() * 100), 2),
        "test": round(float(y_test.mean() * 100), 2),
    },
    "random_state": RANDOM_STATE,
    "python_version": platform.python_version(),
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__,
    "sklearn_version": sklearn.__version__,
    "joblib_version": joblib.__version__,
}
with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, ensure_ascii=False, indent=2)

restored_model = joblib.load(model_path)
check_size = min(100, len(X_test))
restored_probabilities = restored_model.predict_proba(X_test.iloc[:check_size])[:, 1]
np.testing.assert_allclose(restored_probabilities, test_probabilities[:check_size])
print("Модель сохранена: models/work_06_delayed15_model.joblib")
print("Паспорт эксперимента сохранён: models/work_06_delayed15_metadata.json")
print("Проверка повторной загрузки пройдена.")


# %% [markdown]
# ## Выводы по работе № 6

# %%
w06_summary = pd.Series({
    "Строк для моделирования": f"{len(train_df) + len(valid_df) + len(test_df)}",
    "Обучение (январь–август)": f"{len(train_df)}",
    "Валидация (сентябрь–октябрь)": f"{len(valid_df)}",
    "Тест (ноябрь–декабрь)": f"{len(test_df)}",
    "Доля задержек ≥ 15 мин, %": f"{y_train.mean() * 100:.2f} / {y_valid.mean() * 100:.2f} / {y_test.mean() * 100:.2f}",
    "Лучшая модель по валидации": best_model_name,
    "Порог по F1 на валидации": f"{selected_threshold:.2f}",
    "Тестовый AP": f"{test_table.loc[test_table['model_configuration'].str.contains('selected_threshold'), 'average_precision'].iloc[0]:.4f}",
    "Тестовый ROC-AUC": f"{test_table.loc[test_table['model_configuration'].str.contains('selected_threshold'), 'roc_auc'].iloc[0]:.4f}",
    "Тестовый Brier": f"{test_table.loc[test_table['model_configuration'].str.contains('selected_threshold'), 'brier_score'].iloc[0]:.4f}",
})
display(w06_summary.to_frame("Значение"))

# %% [markdown]
# 1. Прогноз формируется до отправления по плановым признакам (`Distance`, `CRSElapsedTime`,
#    `DepartureHourSin`, `DepartureHourCos`, `UniqueCarrier`, `Origin`, `Dest`, `Month`,
#    `DayOfWeek`); фактические времена, задержки, причины и статусы в модель не входят. Это
#    условная модель задержки для выполненных неперенаправленных рейсов, а не прогноз отмен или
#    перенаправлений.
# 2. Временное разделение: январь–август (47 072 строки, доля класса 1 — 23,90 %), сентябрь–октябрь
#    (10 767 строк, 13,72 %), ноябрь–декабрь (10 578 строк, 23,88 %); пересечения периодов
#    отсутствуют, лимиты объёма не сработали. Пропусков во входных признаках нет. Низкая доля
#    задержек в сентябре–октябре объясняет меньший уровень AP на валидации.
# 3. На валидации базовая модель имеет AP 0,1372, ROC-AUC 0,500, Brier 0,1287, accuracy 86,28 %
#    при precision = recall = F1 = 0. Логистическая регрессия даёт AP 0,2236, ROC-AUC 0,6277,
#    Brier 0,1345; дерево глубины 6 — AP 0,1847, ROC-AUC 0,5919, Brier 0,1271. По правилу
#    максимальной AP выбрана логистическая регрессия; порог по максимальному F1 на валидации —
#    0,27 (precision 0,1856, recall 0,5992, F1 0,2834, предупреждение получают 44,3 % рейсов).
# 4. На тесте при выбранном пороге 0,27: precision 0,2935, recall 0,5475, F1 0,3821,
#    accuracy 0,5772, AP 0,3096, ROC-AUC 0,5956, Brier 0,1811; предупреждение получают 44,5 %
#    рейсов. Матрица ошибок: TN 4 723, FP 3 329, FN 1 143, TP 1 383. Базовая модель на тесте:
#    AP 0,2388, ROC-AUC 0,500, Brier 0,1818. Преимущество над базовым ориентиром скромное (AP
#    выше на 0,071, Brier почти не отличается), но по ключевым метрикам модель полезна; высокая
#    accuracy 0,756 у порога 0,5 достигается почти полным отсутствием предупреждений (recall 0,053).
# 5. Качество по группам различается: в ноябре (доля задержек 15,1 %) precision 0,1992, AP 0,2289,
#    в декабре (32,5 %) — precision 0,3826, AP 0,3920 при близком recall (0,576/0,535); у
#    перевозчиков с n ≥ 500 AP лежит в диапазоне 0,2960–0,3723, precision 0,2317–0,3515; для
#    ATL и ORD precision 0,3278 и 0,3580 при доле положительного класса 31,2 % и 33,0 %.
#    Различие precision частично отражает разную долю положительного класса, поэтому пороги по
#    группам не подбирались.
# 6. Категориальный месяц в сентябре–октябре (9, 10) и ноябре–декабре (11, 12) на 100 % отсутствует
#    в обучении; редкие аэропорты — менее 0,1 % строк, перевозчики — 0 %. При
#    `handle_unknown="ignore"` индикаторы неизвестного месяца равны нулю, поэтому модель не
#    улавливает сезонный эффект; это ограничение одного учебного года.
# 7. Вариант 2: для глубин 3, 6 и 10 AP на обучении равна 0,3032, 0,3346 и 0,3548, на валидации —
#    0,1635, 0,1847 и 0,1925; разрыв растёт (0,140 → 0,150 → 0,162) — признак переобучения.
#    По валидации выбрана глубина 10, порог по максимальному F1 на валидации — 0,23; на тесте
#    AP 0,3101, ROC-AUC 0,6045, Brier 0,1777, precision 0,2949, recall 0,6445, F1 0,4046,
#    accuracy 0,5471. Дерево глубины 10 не превзошло логистическую регрессию по валидационной AP
#    (0,1925 против 0,2236), поэтому основная модель не изменилась.
# 8. Расширяющееся окно (логистическая регрессия): AP по месяцам май–август — 0,2845, 0,4601,
#    0,3392 и 0,2944; ROC-AUC — 0,6283, 0,6837, 0,6427 и 0,6269; Brier — 0,1666, 0,1841, 0,1720
#    и 0,1660; доля положительного класса в проверочных месяцах — 19,9, 27,9, 22,9 и 20,8 %.
#    Метрики заметно колеблются вместе с сезонной долей задержек: качество связи признаков с
#    результатом нестабильно во времени, поэтому переносить вывод на другие месяцы и годы нельзя.
# 9. Выбранный `Pipeline` сохранён в `models/work_06_delayed15_model.joblib`, паспорт
#    эксперимента — в `models/work_06_delayed15_metadata.json` (включая версии Python 3.13.2,
#    pandas 3.1.1, scikit-learn 1.9.1, joblib 1.6.0); повторная загрузка воспроизводит вероятности
#    на первых 100 строках теста. Модель применима только к условной совокупности выполненных
#    неперенаправленных рейсов 2008 года; без метеоданных, загрузки и истории борта это учебный
#    ориентир, а не эксплуатационная система.
