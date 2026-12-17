"""Собирает report_tables.json для practicum_report.build.cjs из CSV-отчётов."""

import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"

SEVERITY_RU = {
    "error": "ошибка",
    "warning": "предупреждение",
    "information": "информация",
}


def read_csv(name):
    with open(REPORTS / name, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    checks = [
        [
            row["check"],
            SEVERITY_RU.get(row["severity"], row["severity"]),
            int(row["base_rows"]),
            int(row["violations"]),
            row["status"],
        ]
        for row in read_csv("work_03_quality_checks.csv")
    ]

    passport = [
        [
            row["Поле"],
            row["Содержательный тип"],
            row["Программный тип"],
            row["Единица измерения"],
            row["Момент доступности"],
            row["Пропуски, %"],
        ]
        for row in read_csv("work_01_passport.csv")
    ]

    thresholds = [
        [
            int(row["threshold_minutes"]),
            int(row["departure_count"]),
            round(float(row["departure_share_percent"]), 2),
            int(row["arrival_count"]),
            round(float(row["arrival_share_percent"]), 2),
        ]
        for row in read_csv("work_04_delay_thresholds.csv")
    ]

    hours = {
        str(int(row["hour"])): [
            int(row["flights"]),
            round(float(row["mean_arr_delay"]), 1),
            round(float(row["median_arr_delay"]), 1),
            round(float(row["p90_arr_delay"]), 1),
            round(float(row["iqr_arr_delay"]), 1),
            round(float(row["delayed_15_share"]), 1),
        ]
        for row in read_csv("work_04_hourly_summary.csv")
    }

    monthly = [
        [
            int(row["Month"]),
            int(row["flight_count"]),
            round(float(row["mean_arrival_delay"]), 2),
            round(float(row["median_arrival_delay"]), 1),
            round(float(row["p90_arrival_delay"]), 1),
            round(float(row["delayed_15_share"]), 2),
        ]
        for row in read_csv("work_04_monthly_summary.csv")
    ]

    stats = [
        [
            row[""],
            int(float(row["count"])),
            round(float(row["mean"]), 2),
            round(float(row["median"]), 1),
            round(float(row["std"]), 2),
            round(float(row["q25"]), 1),
            round(float(row["q75"]), 1),
            round(float(row["skewness"]), 2),
        ]
        for row in read_csv("work_04_delay_statistics.csv")
    ]

    exclusions = [
        ["Исходный набор", 70000],
        ["Отменённые рейсы", 1411],
        ["Перенаправленные рейсы", 171],
        ["Выполненные строки без ArrDelay или DepDelay", 0],
        ["Критические ошибки", 1],
        ["Аналитическая выборка", 68417],
    ]

    payload = {
        "checks": checks,
        "passport": passport,
        "thresholds": thresholds,
        "hours": hours,
        "monthly": monthly,
        "stats": stats,
        "exclusions": exclusions,
    }

    target = BASE / "report_tables.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Сохранено: {target} (проверок {len(checks)}, полей паспорта {len(passport)})")


if __name__ == "__main__":
    main()
