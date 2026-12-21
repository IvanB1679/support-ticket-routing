import hashlib
import json
import os
import subprocess
from pathlib import Path

import mlflow


PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"
MLFLOW_DIR = PROJECT_ROOT / "artifacts" / "mlflow"
PROMPTS_DIR = PROJECT_ROOT / "configs" / "prompts"
DATASET_PATH = PROJECT_ROOT / "eval" / "dataset_v1.jsonl"

EXPERIMENT_NAME = "support-ticket-routing"

PROMPT_VERSIONS = ["baseline_v1", "candidate_v2"]


def calculate_hash(path):
    if not path.exists():
        return "not_found"

    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_code_version():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "uncommitted"


def get_active_prompt():
    env_file = PROJECT_ROOT / ".env"

    if not env_file.exists():
        return None

    for line in env_file.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("ACTIVE_PROMPT_VERSION="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")

    return None


def load_report(prompt_version):
    reports = list(
        REPORTS_DIR.glob(
            f"evaluation_{prompt_version}_*.json"
        )
    )

    if not reports:
        raise FileNotFoundError(
            f"Отчёт для {prompt_version} не найден"
        )

    report_path = max(
        reports,
        key=lambda path: path.stat().st_mtime,
    )

    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    if report["prompt_version"] != prompt_version:
        raise ValueError("Версия промпта в отчёте не совпадает")

    return report_path, report


def log_run(prompt_version):
    report_path, report = load_report(prompt_version)

    prompt_path = PROMPTS_DIR / f"{prompt_version}.txt"

    if not prompt_path.exists():
        raise FileNotFoundError(
            f"Промпт не найден: {prompt_path}"
        )

    metrics = report["metrics"]
    active_prompt = get_active_prompt()

    invalid_passed = sum(
        item["passed"] for item in report["invalid_checks"]
    )

    code_version = get_code_version()
    dataset_hash = calculate_hash(DATASET_PATH)
    prompt_hash = calculate_hash(prompt_path)

    with mlflow.start_run(run_name=prompt_version) as run:

        # Параметры запуска
        mlflow.log_params({
            "model_version": report["model_version"],
            "prompt_version": prompt_version,
            "dataset_version": "dataset_v1",
            "total_records": report["total_records"],
            "evaluated_records": report["evaluated_records"],
            "expected_records": report["expected_records"],
        })

        # Основные метрики
        for metric_name in ["accuracy", "macro_f1", "weighted_f1"]:
            if metric_name in metrics:
                mlflow.log_metric(
                    metric_name,
                    metrics[metric_name],
                )

        # Метрики по отдельным категориям
        for category, values in metrics["per_class"].items():
            for metric_name in ["precision", "recall", "f1_score"]:
                mlflow.log_metric(
                    f"{category}_{metric_name}",
                    values[metric_name],
                )

            mlflow.log_metric(
                f"{category}_support",
                values["support"],
            )

        # Проверки невалидных обращений
        mlflow.log_metric(
            "invalid_checks_passed",
            invalid_passed,
        )

        # Теги и версии компонентов
        mlflow.set_tags({
            "model_provider": "Groq",
            "model_version": report["model_version"],
            "prompt_version": prompt_version,
            "dataset_version": "dataset_v1",
            "dataset_sha256": dataset_hash,
            "prompt_sha256": prompt_hash,
            "code_version": code_version,
            "evaluation_date": report["evaluated_at"],
            "quality_gate": "passed",
            "release_status": (
                "active"
                if active_prompt == prompt_version
                else "not_active"
            ),
        })

        # Полный исходный отчёт
        mlflow.log_artifact(
            str(report_path),
            artifact_path="evaluation",
        )

        # Исходный текст промпта
        mlflow.log_artifact(
            str(prompt_path),
            artifact_path="prompt",
        )

        # Матрица ошибок классификации
        mlflow.log_dict(
            metrics["confusion_matrix"],
            "evaluation/confusion_matrix.json",
        )

        # Структурированная трасса одного обращения
        predictions = report.get("predictions", [])

        if predictions:
            example = predictions[0]

            trace = {
                "request_id": example["request_id"],
                "ticket_id": example["id"],
                "text": example["text"],
                "expected": example["expected"],
                "predicted": example["predicted"],
                "correct": example["correct"],
                "confidence": example["confidence"],
                "explanation": example["explanation"],
                "model_version": report["model_version"],
                "prompt_version": prompt_version,
                "dataset_version": "dataset_v1",
            }

            mlflow.log_dict(
                trace,
                "traces/example_trace.json",
            )

        print(f"\nRun создан: {prompt_version}")
        print(f"Run ID: {run.info.run_id}")
        print(f"Macro F1: {metrics['macro_f1']}")
        print(f"Accuracy: {metrics['accuracy']}")
        print(f"Активная версия: {active_prompt}")

        return run.info.run_id


def main():
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)

    database_path = MLFLOW_DIR / "mlflow.db"

    mlflow.set_tracking_uri(
        f"sqlite:///{database_path.as_posix()}"
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    print("Done")

    for prompt_version in PROMPT_VERSIONS:
        log_run(prompt_version)

    print("\nОба запуска сохранены в MLflow.")


if __name__ == "__main__":
    main()
