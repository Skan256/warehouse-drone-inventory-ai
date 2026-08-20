"""
Génération d'images synthétiques d'entrepôt (palettes, cartons) avec
labels au format YOLO, pour compléter le dataset réel.

Repris de Drone_StockVision/scripts/generate_fina.py, chemin absolu
Windows (`C:\\Users\\Skand\\...`) remplacé par un chemin relatif portable.
Le reste de la logique est inchangé par rapport au script original.

Known limitation : dans le projet source, data/synthetic/images et
data/synthetic/labels étaient vides — rien n'indique que ce script ait
été exécuté jusqu'au bout ou que ses images aient servi à un entraînement
réel.
"""
import random
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path("data/synthetic")
IMAGE_DIR = BASE_DIR / "images"
LABEL_DIR = BASE_DIR / "labels"

IMG_WIDTH, IMG_HEIGHT = 1280, 720  # Résolution HD
NUM_IMAGES = 50

OBJECTS = [
    {"name": "palette", "color": (80, 30, 10), "min_size": (150, 100), "max_size": (300, 200)},
    {"name": "carton", "color": (200, 100, 50), "min_size": (80, 60), "max_size": (120, 100)},
]


def create_warehouse_background():
    """Crée un fond d'entrepôt réaliste"""
    img = np.zeros((IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)
    img[:] = (214, 217, 223)  # Couleur béton

    for i in range(3):
        cv2.line(
            img,
            (0, IMG_HEIGHT - 100 - i * 150),
            (IMG_WIDTH, IMG_HEIGHT - 100 - i * 150),
            (180, 180, 180), 2,
        )
    return img


def add_object(img, obj):
    """Ajoute un objet à l'image avec vérification des limites"""
    width = random.randint(obj["min_size"][0], obj["max_size"][0])
    height = random.randint(obj["min_size"][1], obj["max_size"][1])

    x = random.randint(0, IMG_WIDTH - width)
    y = random.randint(IMG_HEIGHT // 2, IMG_HEIGHT - height)

    cv2.rectangle(img, (x, y), (x + width, y + height), obj["color"], -1)

    if obj["name"] == "palette":
        for i in range(3):  # Planches de bois
            cv2.line(
                img, (x, y + i * height // 3),
                (x + width, y + i * height // 3),
                (0, 0, 0), 2,
            )

    return img, (x, y, width, height)


def generate_dataset():
    """Génère le dataset complet (images + labels au format YOLO)"""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)

    for i in range(NUM_IMAGES):
        img = create_warehouse_background()
        labels = []

        for _ in range(random.randint(5, 10)):
            obj = random.choice(OBJECTS)
            img, (x, y, w, h) = add_object(img, obj)

            x_center = (x + w / 2) / IMG_WIDTH
            y_center = (y + h / 2) / IMG_HEIGHT
            width_norm = w / IMG_WIDTH
            height_norm = h / IMG_HEIGHT

            class_id = OBJECTS.index(obj)
            labels.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {width_norm:.6f} {height_norm:.6f}"
            )

        img_path = IMAGE_DIR / f"warehouse_{i:04d}.jpg"
        cv2.imwrite(str(img_path), img)

        label_path = LABEL_DIR / f"warehouse_{i:04d}.txt"
        label_path.write_text("\n".join(labels))

        print(f"✅ {img_path.name}")


if __name__ == "__main__":
    print(f"Génération dans : {IMAGE_DIR}")
    generate_dataset()
    print("\nDataset prêt !")
    print(f"Images: {IMAGE_DIR}")
    print(f"Labels: {LABEL_DIR}")
