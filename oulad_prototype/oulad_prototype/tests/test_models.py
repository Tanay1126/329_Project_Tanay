"""Stage 1: loading the 7 OULAD CSVs."""
import pytest

from src.load import FILES, load_all


def test_all_seven_tables_load(raw_data):
    assert set(raw_data) == set(FILES)
    assert len(raw_data["info"]) == 6
    assert len(raw_data["student_vle"]) == 8


def test_student_vle_uses_compact_types(raw_data):
    sv = raw_data["student_vle"]
    assert list(sv.columns) == ["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"]
    assert str(sv["code_module"].dtype) == "category"
    assert str(sv["date"].dtype) == "int16"


def test_missing_files_give_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Unzip the Kaggle archive"):
        load_all(tmp_path)
