from pathlib import Path

import mlflow


ROOT = Path(__file__).resolve().parent.parent

DB_PATH = ROOT / "artifacts" / "mlflow" / "mlflow.db"
PROMPT_PATH = ROOT / "configs" / "prompts" / "candidate_v2.txt"

PROMPT_NAME = "support-ticket-routing"


def main():
    mlflow.set_tracking_uri(
        f"sqlite:///{DB_PATH.as_posix()}"
    )

    template = PROMPT_PATH.read_text(encoding="utf-8")

    prompt = mlflow.genai.register_prompt(
        name=PROMPT_NAME,
        template=template,
        commit_message="Register evaluated candidate_v2 prompt",
        tags={
            "prompt_version": "candidate_v2",
            "model_version": "openai/gpt-oss-120b",
            "dataset_version": "dataset_v1",
            "evaluation": "macro_f1=1.0",
            "status": "selected",
        },
    )

    print("Промпт зарегистрирован")
    print("Name:", prompt.name)
    print("Version:", prompt.version)
    print("Commit:", prompt.commit_message)


if __name__ == "__main__":
    main()
