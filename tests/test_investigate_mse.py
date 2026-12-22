import csv
from pathlib import Path

import numpy as np

import vidutils.breaks.investigate_mse as investigate_mse


def test_shifted_mse_returns_best_offset() -> None:
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    reference = np.zeros((8, 8, 3), dtype=np.uint8)
    reference[0, 0, 0] = 1

    def distance(_frame: np.ndarray, shifted_reference: np.ndarray) -> float:
        return 0.0 if shifted_reference[1, 2, 0] == 1 else 10.0

    original = investigate_mse.calculate_mse_between_frames
    investigate_mse.calculate_mse_between_frames = distance
    try:
        assert investigate_mse.shifted_mse(frame, reference, 3) == (0.0, 1, 2)
    finally:
        investigate_mse.calculate_mse_between_frames = original


def test_append_csv_writes_header_once_and_appends_rows(tmp_path: Path) -> None:
    output = tmp_path / "samples.csv"
    row = {field: field for field in investigate_mse.CSV_FIELDS}

    investigate_mse.append_csv(output, [row], overwrite=False)
    investigate_mse.append_csv(output, [row], overwrite=False)

    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert rows[0]["frame_s"] == "frame_s"


def test_print_best_matches_reports_lowest_mse_per_reference(capsys) -> None:
    investigate_mse.print_best_matches(
        [
            {
                "reference_name": "first.png",
                "frame_s": "10.000",
                "mse": "12.5",
                "shifted_mse": "12.5",
                "expected_s": "10.000",
            },
            {
                "reference_name": "first.png",
                "frame_s": "11.000",
                "mse": "4.5",
                "shifted_mse": "4.5",
                "expected_s": "10.000",
            },
            {
                "reference_name": "second.png",
                "frame_s": "12.000",
                "mse": "8.0",
                "shifted_mse": "8.0",
                "expected_s": "10.000",
            },
        ]
    )

    assert capsys.readouterr().out.splitlines() == [
        "first.png: frame_s=11.000 mse=4.5 shifted_mse=4.5 expected_s=10.000",
        "second.png: frame_s=12.000 mse=8.0 shifted_mse=8.0 expected_s=10.000",
    ]
