from pipeline.validate import validate_report


def make_report(
    macro_f1=1.0,
    evaluated=16,
    expected=16,
    invalid_passed=True,
):
    return {
        "model_version": "test-model",
        "prompt_version": "candidate_v2",
        "evaluated_records": evaluated,
        "expected_records": expected,
        "invalid_checks": [
            {"passed": invalid_passed},
            {"passed": invalid_passed},
        ],
        "metrics": {
            "macro_f1": macro_f1,
        },
    }


def test_quality_gate_passes(tmp_path):
    report_path = tmp_path / "report.json"
    import json

    report_path.write_text(
        json.dumps(make_report()),
        encoding="utf-8",
    )

    assert validate_report(report_path) is True


def test_quality_gate_blocks_low_f1(tmp_path):
    report_path = tmp_path / "report.json"
    import json

    report_path.write_text(
        json.dumps(make_report(macro_f1=0.65)),
        encoding="utf-8",
    )

    assert validate_report(report_path) is False


def test_quality_gate_blocks_incomplete_evaluation(tmp_path):
    report_path = tmp_path / "report.json"
    import json

    report_path.write_text(
        json.dumps(make_report(evaluated=14)),
        encoding="utf-8",
    )

    assert validate_report(report_path) is False


def test_quality_gate_blocks_invalid_requests(tmp_path):
    report_path = tmp_path / "report.json"
    import json

    report_path.write_text(
        json.dumps(make_report(invalid_passed=False)),
        encoding="utf-8",
    )

    assert validate_report(report_path) is False
