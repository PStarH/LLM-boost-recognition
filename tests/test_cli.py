from __future__ import annotations

from pathlib import Path

from llm_boost.cli import main


def test_demo_generates_image_and_prints_cleaned_text(tmp_path: Path, capsys) -> None:
    code = main(["demo", "--out-dir", str(tmp_path)])

    captured = capsys.readouterr()
    assert code == 0
    assert (tmp_path / "sample.png").is_file()
    assert "raw text" in captured.out
    assert "cleaned text" in captured.out
    assert "quick brown fox" in captured.out.lower()


def test_demo_flag_is_an_alias(tmp_path: Path, capsys) -> None:
    code = main(["--demo", "--out-dir", str(tmp_path)])

    captured = capsys.readouterr()
    assert code == 0
    assert (tmp_path / "sample.png").is_file()
    assert "cleaned text" in captured.out


def test_demo_without_tesseract_still_succeeds(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    monkeypatch.setattr("llm_boost.cli.tesseract_available", lambda: False)

    code = main(["demo", "--out-dir", str(tmp_path)])

    captured = capsys.readouterr()
    assert code == 0
    assert "OCR was not run" in captured.out
    assert "Tesseract is not installed" in captured.err


def test_ocr_missing_input_returns_exit_code(tmp_path: Path, capsys) -> None:
    code = main(["ocr", str(tmp_path / "missing.png")])

    captured = capsys.readouterr()
    assert code == 2
    assert "not found" in captured.err.lower()


def test_ocr_rejects_unreadable_image(tmp_path: Path, capsys) -> None:
    path = tmp_path / "not-an-image.png"
    path.write_text("hello", encoding="utf-8")

    code = main(["ocr", str(path)])

    captured = capsys.readouterr()
    assert code == 2
    assert "unsupported or unreadable image" in captured.err.lower()
