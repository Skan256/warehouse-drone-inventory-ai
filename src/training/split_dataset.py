"""
Répartit aléatoirement une partie des images (et leurs labels) du dossier
d'entraînement vers un dossier de validation.

Repris tel quel de industry_dataset3/split_dataset.py (chemins déjà
relatifs dans le script original).
"""
import os
import random
import shutil

TRAIN_IMG = "data/converted/images/train"
TRAIN_LBL = "data/converted/labels/train"
VALID_IMG = "data/converted/images/valid"
VALID_LBL = "data/converted/labels/valid"

NB_VALID = 20  # Nombre d'images à déplacer vers valid


def main(nb_valid: int = NB_VALID):
    os.makedirs(VALID_IMG, exist_ok=True)
    os.makedirs(VALID_LBL, exist_ok=True)

    images = [f for f in os.listdir(TRAIN_IMG) if f.endswith((".jpg", ".png"))]
    selected = random.sample(images, min(nb_valid, len(images)))

    for img in selected:
        label = img.rsplit(".", 1)[0] + ".txt"
        shutil.move(os.path.join(TRAIN_IMG, img), os.path.join(VALID_IMG, img))
        shutil.move(os.path.join(TRAIN_LBL, label), os.path.join(VALID_LBL, label))

    print(f"{len(selected)} images déplacées dans le dossier valid.")


if __name__ == "__main__":
    main()
