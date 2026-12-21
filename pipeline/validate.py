import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"

MIN_MACRO_F1 = 0.80


def find_latest_report(prompt_version):
    """Находит последний отчёт выбранной версии."""

    reports = list(
        REPORTS_DIR.glob(
            f"evaluation_{prompt_version}_*.json"
        )
    )

    if not reports:
        raise FileNotFoundError(
            f"Отчёты для {prompt_version} не найдены"
        )

    return max(reports, key=lambda path: path.stat().st_mtime)


def validate_report(report_path):
    """Проверяет отчёт по правилам Quality Gate."""

    with open(report_path, "r", encoding="utf-8") as file:
        report = json.load(file)

    metrics = report["metrics"]

    macro_f1 = metrics["macro_f1"]

    evaluated = report["evaluated_records"]
    expected = report["expected_records"]

    invalid_checks = report["invalid_checks"]

    checks = {
        "Macro F1 >= 0.80": macro_f1 >= MIN_MACRO_F1,

        "Все корректные записи обработаны":
            evaluated == expected,

        "Все невалидные запросы отклонены":
            bool(invalid_checks)
            and all(item["passed"] for item in invalid_checks),
    }

    print("Quality gate")

    print(f"Модель: {report['model_version']}")
    print(f"Промпт: {report['prompt_version']}")
    print(f"Отчёт: {report_path.name}")

    print("\nПроверки:")

    for name, passed in checks.items():
        status = "pass" if passed else "fail"

        print(f"[{status}] {name}")

    print("\nРезультаты")

    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Минимум:  {MIN_MACRO_F1:.2f}")

    print(
        f"Обработано корректных записей: "
        f"{evaluated}/{expected}"
    )

    print(
        f"Проверено невалидных записей: "
        f"{sum(item['passed'] for item in invalid_checks)}"
        f"/{len(invalid_checks)}"
    )

    passed = all(checks.values())

    if passed:
        print("Quality gate: pass")
        print("Версия прошла проверку качества.")
    else:
        print("Quality gate: fail")
        print("Публикация версии заблокирована.")

    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prompt",
        choices=["baseline_v1", "candidate_v2"],
        default="candidate_v2",
    )

    args = parser.parse_args()

    try:
        report_path = find_latest_report(args.prompt)
        success = validate_report(report_path)

        sys.exit(0 if success else 1)

    except Exception as error:
        print(f"Ошибка проверки: {error}")
        sys.exit(1)
