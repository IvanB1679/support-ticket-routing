from datetime import datetime, timezone
from pathlib import Path

from airflow import DAG
from airflow.providers.standard.operators.bash import BashOperator


PROJECT_ROOT = Path("/mnt/c/Users/tooli/support-ticket-routing")
PYTHON = "/home/bivan/project-venv/bin/python"

with DAG(
    dag_id="support_ticket_routing_pipeline",
    description="Prepare, evaluate, validate and publish ticket routing prompt",
    start_date=datetime(2026, 12, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["support-tickets", "mlflow", "pipeline"],
) as dag:

    prepare = BashOperator(
        task_id="prepare",
        bash_command=f"""
            set -e
            cd {PROJECT_ROOT}
            {PYTHON} pipeline/prepare.py
        """,
    )

    evaluate = BashOperator(
        task_id="evaluate",
        bash_command=f"""
            set -e
            cd {PROJECT_ROOT}

            REPORT=$(ls -1t artifacts/reports/evaluation_candidate_v2_*.json 2>/dev/null | head -n 1)

            if [ -z "$REPORT" ]; then
                echo "Отчёт candidate_v2 не найден"
                exit 1
            fi

            echo "Повторно используем готовый отчёт: $REPORT"
            echo "Новые запросы к Groq не выполняются."
        """,
    )

    validate = BashOperator(
        task_id="validate",
        bash_command=f"""
            set -e
            cd {PROJECT_ROOT}

            {{% if dag_run.conf.get('simulate_failure', false) %}}
            echo "Тестовый сбой: проверка заблокирована."
            exit 1
            {{% endif %}}

            {PYTHON} pipeline/validate.py --prompt candidate_v2
        """,
    )

    publish = BashOperator(
        task_id="publish",
        bash_command=f"""
            set -e
            cd {PROJECT_ROOT}
            {PYTHON} pipeline/publish.py --prompt candidate_v2
        """,
    )

    prepare >> evaluate >> validate >> publish
