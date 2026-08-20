"""
Tests unitaires sur les parties du projet qui ne nécessitent ni GPU,
ni caméra, ni modèle entraîné (TensorFlow/YOLO ne sont donc pas requis
pour ces tests-là). Lancer avec : pytest tests/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import DATA_CONFIG  # noqa: E402


def test_data_config_has_three_warehouse_classes():
    assert len(DATA_CONFIG["CLASSES"]) == 3
    names = {c["name"] for c in DATA_CONFIG["CLASSES"].values()}
    assert names == {"palette", "colis", "chariot"}


def test_data_config_image_size_is_positive():
    assert DATA_CONFIG["IMG_SIZE"] > 0


def test_dataset_yaml_declares_six_classes():
    import yaml

    dataset_yaml = Path(__file__).resolve().parent.parent / "data" / "dataset.yaml"
    content = yaml.safe_load(dataset_yaml.read_text())
    assert content["nc"] == 6
    assert len(content["names"]) == 6
    assert "pallet" in content["names"]
