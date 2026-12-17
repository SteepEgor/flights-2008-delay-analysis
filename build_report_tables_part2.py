"""Собирает report_tables_part2.json для practicum_report_part2.build.cjs."""

import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"


def read_csv(name):
    with open(REPORTS / name, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def f(value, digits=2):
    return f"{float(value):.{digits}f}".replace(".", ",")


def i(value):
    return f"{int(float(value)):,}".replace(",", " ")


def pct(value, digits=1):
    return f"{float(value):.{digits}f}".replace(".", ",")


def main():
    monthly = read_csv("work_05_monthly_summary.csv")
    hourly = read_csv("work_05_hourly_summary.csv")
    origins = [r for r in read_csv("work_05_origin_summary.csv") if r["eligible_for_ranking"] == "True"]
    dests = [r for r in read_csv("work_05_destination_summary.csv") if r["eligible_for_ranking"] == "True"]
    routes = [r for r in read_csv("work_05_route_summary.csv") if r["eligible_for_ranking"] == "True"]
    carriers = read_csv("work_05_carrier_ranking.csv")
    status = read_csv("work_05_status_summary.csv")
    diagnostics = read_csv("work_05_standardization_diagnostics.csv")
    sensitivity = read_csv("work_05_group_size_sensitivity.csv")
    uncertainty = read_csv("work_05_variant_uncertainty.csv")[0]

    monthly_table = [["Месяц", "Рейсов", "Среднее, мин", "Медиана, мин", "90-й процентиль, мин", "Доля ≥ 15 мин, %"]]
    for r in monthly:
        monthly_table.append([r["Month"], i(r["n_flights"]), f(r["mean_arr_delay"]),
                              f(r["median_arr_delay"], 1), f(r["p90_arr_delay"], 1), pct(r["delayed15_percent"])])

    hour_table = [["Час", "Рейсов", "Среднее, мин", "Медиана, мин", "90-й процентиль, мин", "Доля ≥ 15 мин, %"]]
    hour_by_id = {int(r["ScheduledDepartureHour"]): r for r in hourly}
    for hh in [0, 6, 9, 12, 15, 17, 19, 20, 22]:
        r = hour_by_id[hh]
        hour_table.append([str(hh), i(r["n_flights"]), f(r["mean_arr_delay"], 1),
                           f(r["median_arr_delay"], 1), f(r["p90_arr_delay"], 1), pct(r["delayed15_percent"])])

    origin_table = [["Аэропорт", "Рейсов", "Средняя задержка отправления, мин", "Доля ≥ 15 мин, %"]]
    origins_sorted = sorted(origins, key=lambda r: float(r["mean_dep_delay"]), reverse=True)[:10]
    for r in origins_sorted:
        origin_table.append([r["Origin"], i(r["n_flights"]), f(r["mean_dep_delay"]), pct(r["delayed15_percent"])])

    dest_table = [["Аэропорт", "Рейсов", "Средняя задержка прибытия, мин", "Доля ≥ 15 мин, %"]]
    dests_sorted = sorted(dests, key=lambda r: float(r["delayed15_percent"]), reverse=True)[:10]
    for r in dests_sorted:
        dest_table.append([r["Dest"], i(r["n_flights"]), f(r["mean_arr_delay"]), pct(r["delayed15_percent"])])

    route_table = [["Маршрут", "Рейсов", "Среднее, мин", "Медиана, мин", "90-й процентиль, мин", "Доля ≥ 15 мин, %", "Перевозчиков"]]
    routes_sorted = sorted(routes, key=lambda r: float(r["delayed15_percent"]), reverse=True)[:10]
    for r in routes_sorted:
        route_table.append([r["Route"], i(r["n_flights"]), f(r["mean_arr_delay"]), f(r["median_arr_delay"], 1),
                            f(r["p90_arr_delay"], 1), pct(r["delayed15_percent"]), r["n_carriers"]])

    carrier_table = [["Перевозчик", "Рейсов", "Среднее", "Медиана", "90-й процентиль", "Доля ≥ 15 мин, %", "Ранг по среднему", "Ранг по доле"]]
    carriers_sorted = sorted(carriers, key=lambda r: int(float(r["rank_delayed15_percent"])))
    for r in carriers_sorted:
        carrier_table.append([r["UniqueCarrier"], i(r["n_flights"]), f(r["mean_arr_delay"]),
                              f(r["median_arr_delay"], 1), f(r["p90_arr_delay"], 1), pct(r["delayed15_percent"]),
                              str(int(float(r["rank_mean_arr_delay"]))), str(int(float(r["rank_delayed15_percent"])))])

    status_table = [["Перевозчик", "Статус известен", "Отменено", "Отмен, %", "Перенапр.", "Перенапр., %", "В выборке", "Доля ≥ 15, %"]]
    status_sorted = sorted(status, key=lambda r: float(r["n_status_known"]), reverse=True)[:5]
    carrier_by_code = {r["UniqueCarrier"]: r for r in read_csv("work_05_carrier_summary_all_groups.csv")}
    for r in status_sorted:
        analysis_row = carrier_by_code.get(r["UniqueCarrier"], {})
        status_table.append([
            r["UniqueCarrier"], i(r["n_status_known"]), i(r["cancelled_count"]), pct(r["cancelled_percent"]),
            i(r["diverted_count"]), pct(r["diverted_percent"]), i(analysis_row.get("n_flights", 0)),
            pct(analysis_row.get("delayed15_percent", 0)),
        ])

    diag_table = [["Показатель", "Значение"]]
    diag_names = {
        "selected_carriers": "Выбранные перевозчики",
        "max_cell_size_any_carrier_route_month": "Максимальный размер ячейки «маршрут–месяц–перевозчик»",
        "common_route_month_cells": "Общих ячеек «маршрут–месяц» у пары",
        "common_cells_ge_10": "Общих ячеек с ≥ 10 рейсами у каждого",
        "common_cells_ge_50": "Общих ячеек с ≥ 50 рейсами у каждого",
        "common_cells_ge_100": "Общих ячеек с ≥ 100 рейсами у каждого",
        "max_min_common_cell_size": "Максимум минимума рейсов в общей ячейке",
        "standardization_min_cell_size": "Требуемый порог размера ячейки",
    }
    for r in diagnostics:
        diag_table.append([diag_names.get(r["metric"], r["metric"]), r["value"]])

    sensitivity_table = [["Минимальный размер группы", "Аэропортов прошли порог", "Топ-5 аэропортов отправления по доле ≥ 15 мин"]]
    for r in sensitivity:
        sensitivity_table.append([r["minimum_group_size"], r["n_eligible_airports"], r["top5_by_delayed15"]])

    uncertainty_table = [["Оценка доли ≥ 15 мин, %", "Рейсов", "Уилсон 95%, %", "Bootstrap по дням 95%, %", "Дней", "Повторений"]]
    uncertainty_table.append([
        f(uncertainty["estimate_percent"], 2), i(uncertainty["n_flights"]),
        f"{f(uncertainty['wilson_low_percent'], 2)}–{f(uncertainty['wilson_high_percent'], 2)}",
        f"{f(uncertainty['bootstrap_low_percent'], 2)}–{f(uncertainty['bootstrap_high_percent'], 2)}",
        uncertainty["n_days"], uncertainty["bootstrap_replicates"],
    ])

    split = read_csv("work_06_split_summary.csv")
    split_table = [["Выборка", "Строк", "Период", "Доля класса 1, %"]]
    split_names = {"train": "Обучение", "validation": "Валидация", "test": "Тест"}
    for r in split:
        split_table.append([split_names.get(r["split"], r["split"]), i(r["n_used"]),
                            f"{r['date_min']} — {r['date_max']}", f(r["positive_percent_used"], 2)])

    validation = read_csv("work_06_validation_metrics.csv")
    validation_table = [["Модель", "AP", "ROC-AUC", "Brier", "Accuracy", "Precision", "Recall", "F1"]]
    model_names = {"dummy_prior": "Базовая (prior)", "logistic_regression": "Логистическая регрессия", "decision_tree": "Дерево (depth 6)"}
    for r in validation:
        validation_table.append([model_names.get(r["model"], r["model"]), f(r["average_precision"], 4), f(r["roc_auc"], 4),
                                 f(r["brier_score"], 4), f(r["accuracy"], 4), f(r["precision"], 4),
                                 f(r["recall"], 4), f(r["f1"], 4)])

    test = read_csv("work_06_test_metrics.csv")
    test_table = [["Конфигурация", "Порог", "Precision", "Recall", "F1", "AP", "ROC-AUC", "Brier"]]
    test_names = {
        "dummy_prior_t0.5": "Базовая (prior), t = 0,5",
        "logistic_regression_t0.5": "Логистическая регрессия, t = 0,5",
        "logistic_regression_selected_threshold": "Логистическая регрессия, t = 0,27",
    }
    for r in test:
        test_table.append([test_names.get(r["model_configuration"], r["model_configuration"]),
                           f(r["threshold"], 2), f(r["precision"], 4), f(r["recall"], 4), f(r["f1"], 4),
                           f(r["average_precision"], 4), f(r["roc_auc"], 4), f(r["brier_score"], 4)])

    groups = read_csv("work_06_test_group_metrics.csv")
    group_table = [["Группа", "N", "Доля класса 1, %", "Precision", "Recall", "F1", "AP", "ROC-AUC"]]
    group_names = {"month 11": "Месяц 11 (ноябрь)", "month 12": "Месяц 12 (декабрь)"}
    for r in groups:
        label = r["group_type"] + " " + r["group_value"]
        if label in group_names:
            label = group_names[label]
        elif r["group_type"] == "carrier":
            label = "Перевозчик " + r["group_value"]
        elif r["group_type"] == "origin":
            label = "Аэропорт отправления " + r["group_value"]
        group_table.append([label, i(r["n"]), pct(r["positive_percent"]), f(r["precision"], 4),
                            f(r["recall"], 4), f(r["f1"], 4), f(r["average_precision"], 4), f(r["roc_auc"], 4)])

    unseen = read_csv("work_06_unseen_categories.csv")
    unseen_table = [["Признак", "Выборка", "Новых строк", "Доля, %", "Новые значения"]]
    for r in unseen:
        if int(r["unseen_rows"]) > 0:
            unseen_table.append([r["feature"], "валидация" if r["split"] == "validation" else "тест",
                                 i(r["unseen_rows"]), f(r["unseen_percent"], 2), r["unseen_values"]])

    tree = read_csv("work_06_variant_tree_depth.csv")
    tree_table = [["max_depth", "AP обучение", "ROC-AUC обучение", "AP валидация", "ROC-AUC валидация", "Brier валидация", "Разрыв AP"]]
    for r in tree:
        gap = float(r["train_average_precision"]) - float(r["valid_average_precision"])
        tree_table.append([r["max_depth"], f(r["train_average_precision"], 4), f(r["train_roc_auc"], 4),
                           f(r["valid_average_precision"], 4), f(r["valid_roc_auc"], 4),
                           f(r["valid_brier_score"], 4), f(gap, 4)])

    tree_test = read_csv("work_06_variant_tree_test.csv")[0]
    tree_test_table = [["max_depth", "Порог по F1", "Precision", "Recall", "F1", "Accuracy", "AP", "ROC-AUC", "Brier"]]
    tree_test_table.append([tree_test["max_depth"], f(tree_test["threshold"], 2), f(tree_test["precision"], 4),
                            f(tree_test["recall"], 4), f(tree_test["f1"], 4), f(tree_test["accuracy"], 4),
                            f(tree_test["average_precision"], 4), f(tree_test["roc_auc"], 4), f(tree_test["brier_score"], 4)])

    expanding = read_csv("work_06_expanding_window.csv")
    expanding_table = [["Обучение", "Проверка", "Строк обучения", "Строк проверки", "Доля класса 1, %", "AP", "ROC-AUC", "Brier"]]
    month_names = {5: "май", 6: "июнь", 7: "июль", 8: "август"}
    for r in expanding:
        expanding_table.append([r["train_months"], month_names.get(int(r["check_month"]), r["check_month"]),
                                i(r["n_train"]), i(r["n_check"]), f(r["positive_percent"], 2),
                                f(r["average_precision"], 4), f(r["roc_auc"], 4), f(r["brier_score"], 4)])

    payload = {
        "monthly": monthly_table,
        "hourly": hour_table,
        "origin_top": origin_table,
        "dest_top": dest_table,
        "route_top": route_table,
        "carriers": carrier_table,
        "status": status_table,
        "diagnostics": diag_table,
        "sensitivity": sensitivity_table,
        "uncertainty": uncertainty_table,
        "split": split_table,
        "validation": validation_table,
        "test": test_table,
        "groups": group_table,
        "unseen": unseen_table,
        "tree": tree_table,
        "tree_test": tree_test_table,
        "expanding": expanding_table,
    }
    target = BASE / "report_tables_part2.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Сохранено: {target}")


if __name__ == "__main__":
    main()
