"""
Entraînement d'un modèle YOLO (Ultralytics) sur le dataset d'entrepôt
(6 classes : box-pallet-wooden, forklift, pallet, pallet_truck,
small_load_carrier, stillage — voir data/dataset.yaml).

Repris de Drone_Software/Untitled-1.py, avec le chemin absolu Windows
d'origine remplacé par un chemin relatif portable.

Known limitation : dans le projet source, 12 tentatives d'entraînement
ont été lancées (dossiers runs/detect/dataset, dataset2-5,
warehouse_counter, warehouse_counter2-3, warehouse_model, warehouse_model2-4)
et AUCUNE n'a produit de poids sauvegardés (dossiers weights/ vides à
chaque fois) — chaque run a dû être interrompu avant la fin. Ce script
n'a donc jamais été vérifié comme produisant un modèle entraîné utilisable.
Il est fourni tel quel pour permettre de relancer un entraînement complet.
"""
from ultralytics import YOLO

DATA_YAML = "data/dataset.yaml"


def main(epochs: int = 50, imgsz: int = 640):
    model = YOLO("yolov8n.pt")  # poids pré-entraînés, téléchargés automatiquement
    model.train(
        data=DATA_YAML,
        epochs=epochs,
        imgsz=imgsz,
        name="warehouse_yolo",
    )


if __name__ == "__main__":
    main()
