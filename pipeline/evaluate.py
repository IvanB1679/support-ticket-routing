import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "eval" / "dataset_v1.jsonl"
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"

CATEGORIES = [
    "account_access",
    "billing",
    "delivery",
    "returns",
    "technical_support",
    "other",
]


def calculate_metrics(y_true, y_pred):
    """Рассчитывает основные метрики классификации."""

    total = len(y_true)
    correct = sum(
        true == pred
        for true, pred in zip(y_true, y_pred)
    )

    confusion = {
        actual: {predicted: 0 for predicted in CATEGORIES}
        for actual in CATEGORIES
    }

    for true, pred in zip(y_true, y_pred):
        confusion[true][pred] += 1

    per_class = {}

    for category in CATEGORIES:
        tp = confusion[category][category]

        fp = sum(
            confusion[actual][category]
            for actual in CATEGORIES
            if actual != category
        )

        fn = sum(
            confusion[category][predicted]
            for predicted in CATEGORIES
            if predicted != category
        )

        support = sum(confusion[category].values())

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        per_class[category] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "support": support,
        }

    macro_f1 = sum(
        item["f1_score"] for item in per_class.values()
    ) / len(CATEGORIES)

    total_support = sum(
        item["support"] for item in per_class.values()
    )

    weighted_f1 = (
        sum(
            item["f1_score"] * item["support"]
            for item in per_class.values()
        ) / total_support
        if total_support else 0
    )

    return {
        "accuracy": round(correct / total, 4) if total else 0,
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def load_dataset():
    """Загружает тестовые обращения из JSONL."""

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def evaluate(prompt_version, delay):
    """Запускает оценку выбранной версии промпта."""

    load_dotenv(PROJECT_ROOT / ".env")

    from app.routing_service import RoutingService

    dataset = load_dataset()

    service = RoutingService(
        prompt_version=prompt_version
    )

    y_true = []
    y_pred = []

    predictions = []
    invalid_checks = []

    api_calls = 0

    print(f"\nВерсия промпта: {prompt_version}")
    print(f"Всего записей: {len(dataset)}")
    print("-" * 50)

    for item in dataset:
        ticket_id = item["id"]
        text = item["text"]
        expected = item["expected_category"]
        kind = item["kind"]

        # Проверяем некорректные обращения без API
        if kind == "invalid":
            try:
                service.classify(text)
                passed = False
                error = "Пустой текст не был отклонён"

            except ValueError:
                passed = True
                error = None

            invalid_checks.append({
                "id": ticket_id,
                "passed": passed,
                "error": error,
            })

            print(
                f"{ticket_id}: invalid check = "
                f"{'OK' if passed else 'FAILED'}"
            )
            continue

        # Соблюдаем ограничение частоты API
        if api_calls > 0:
            time.sleep(delay)

        api_calls += 1

        try:
            result = service.classify(text)

            predicted = result.category

            y_true.append(expected)
            y_pred.append(predicted)

            predictions.append({
                "id": ticket_id,
                "text": text,
                "expected": expected,
                "predicted": predicted,
                "correct": expected == predicted,
                "confidence": result.confidence,
                "explanation": result.explanation,
                "request_id": result.request_id,
            })

            status = "OK" if expected == predicted else "ERROR"

            print(
                f"{ticket_id}: {predicted} | "
                f"confidence={result.confidence:.2f} | {status}"
            )

        except Exception as error:
            print(f"{ticket_id}: API ERROR: {error}")

            predictions.append({
                "id": ticket_id,
                "expected": expected,
                "error": str(error),
            })

            # При ограничении API прекращаем запросы
            if "429" in str(error):
                print("Остановка: ограничение API.")
                break

    metrics = calculate_metrics(y_true, y_pred)

    report = {
        "evaluated_at": datetime.now().isoformat(),
        "model_version": service.model_version,
        "prompt_version": prompt_version,
        "total_records": len(dataset),
        "evaluated_records": len(y_true),
        "expected_records": len(dataset) - len(invalid_checks),
        "invalid_checks": invalid_checks,
        "metrics": metrics,
        "predictions": predictions,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = (
        REPORTS_DIR /
        f"evaluation_{prompt_version}_{timestamp}.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("Результаты")

    print(f"Accuracy:    {metrics['accuracy']:.4f}")
    print(f"Macro F1:    {metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")

    print(
        f"Обработано: {len(y_true)} / "
        f"{report['expected_records']}"
    )

    print(
        f"Некорректные обращения: "
        f"{sum(x['passed'] for x in invalid_checks)} / "
        f"{len(invalid_checks)}"
    )

    print(f"\nОтчёт сохранён: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prompt",
        choices=["baseline_v1", "candidate_v2"],
        default="baseline_v1",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=6.5,
    )

    args = parser.parse_args()

    evaluate(
        prompt_version=args.prompt,
        delay=args.delay,
    )
