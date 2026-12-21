import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"
ENV_FILE = PROJECT_ROOT / ".env"
MIN_MACRO_F1 = 0.80


def find_latest_report(prompt_version):
    reports = list(
        REPORTS_DIR.glob(f"evaluation_{prompt_version}_*.json")
    )

    if not reports:
        raise FileNotFoundError(
            f"Отчёты для {prompt_version} не найдены"
        )

    return max(reports, key=lambda path: path.stat().st_mtime)


def check_quality_gate(report_path):
    with open(report_path, "r", encoding="utf-8") as file:
        report = json.load(file)

    metrics = report["metrics"]
    invalid_checks = report["invalid_checks"]

    checks = {
        "Macro F1 >= 0.80":
            metrics["macro_f1"] >= MIN_MACRO_F1,
        "Все корректные записи обработаны":
            report["evaluated_records"] == report["expected_records"],
        "Все невалидные запросы отклонены":
            bool(invalid_checks)
            and all(item["passed"] for item in invalid_checks),
    }

    return report, checks


def activate_prompt(prompt_version):
    if not ENV_FILE.exists():
        raise FileNotFoundError("Файл .env не найден")

    content = ENV_FILE.read_text(encoding="utf-8")

    pattern = r"(?m)^\s*ACTIVE_PROMPT_VERSION\s*=.*$"
    replacement = f"ACTIVE_PROMPT_VERSION={prompt_version}"

    if re.search(pattern, content):
        content = re.sub(pattern, replacement, content)
    else:
        if content and not content.endswith("\n"):
            content += "\n"
        content += replacement + "\n"

    ENV_FILE.write_text(content, encoding="utf-8")


def publish(prompt_version, activate=False):
    report_path = find_latest_report(prompt_version)
    report, checks = check_quality_gate(report_path)

    print("Publish check")
    print(f"Модель: {report['model_version']}")
    print(f"Промпт: {prompt_version}")
    print(f"Отчёт: {report_path.name}")

    print("\nПроверки качества:")
    for name, passed in checks.items():
        status = "pass" if passed else "fail"
        print(f"[{status}] {name}")

    if not all(checks.values()):
        print("\nПубликация заблокирована: Quality Gate не пройден.")
        return False

    if activate:
        activate_prompt(prompt_version)
        print("\nВерсия промпта активирована в .env.")
    else:
        print("\nПроверка пройдена. Файл .env не изменён.")
        print("Для активации добавьте параметр --activate.")

    print("\nPublish: succses")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prompt",
        choices=["baseline_v1", "candidate_v2"],
        default="candidate_v2",
    )
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Активировать версию промпта в .env",
    )

    args = parser.parse_args()

    try:
        success = publish(args.prompt, args.activate)
        sys.exit(0 if success else 1)
    except Exception as error:
        print(f"Ошибка публикации: {error}")
        sys.exit(1)
