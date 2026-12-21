import hashlib
import json
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "eval" / "dataset_v1.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "prepared"


def prepare():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Датасет не найден: {DATASET_PATH}"
        )

    records = []

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Ошибка JSON в строке {line_number}: {error}"
                )

            required_fields = {
                "id",
                "text",
                "expected_category",
                "kind",
            }

            missing = required_fields - record.keys()

            if missing:
                raise ValueError(
                    f"Строка {line_number}: отсутствуют поля {missing}"
                )

            records.append(record)

    if not records:
        raise ValueError("Датасет пустой")

    valid_count = sum(
        record["kind"] != "invalid"
        for record in records
    )

    invalid_count = sum(
        record["kind"] == "invalid"
        for record in records
    )

    file_hash = hashlib.sha256(
        DATASET_PATH.read_bytes()
    ).hexdigest()

    manifest = {
        "prepared_at": datetime.now().isoformat(),
        "dataset": str(DATASET_PATH),
        "sha256": file_hash,
        "total_records": len(records),
        "valid_records": valid_count,
        "invalid_records": invalid_count,
        "dataset_version": "dataset_v1",
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "dataset_v1_manifest.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("Подготовка датасета завершена")
    print(f"Всего записей: {len(records)}")
    print(f"Обычных: {valid_count}")
    print(f"Некорректных: {invalid_count}")
    print(f"SHA-256: {file_hash}")
    print(f"Manifest: {output_path}")


if __name__ == "__main__":
    prepare()