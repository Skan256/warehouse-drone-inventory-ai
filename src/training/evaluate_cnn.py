"""
Évaluation du modèle CNN entraîné (train_cnn_classifier.py) sur un jeu
de test.

Repris de Drone_Software/x.py, chemin absolu Windows remplacé par un
argument en ligne de commande (portable).
"""
import argparse
import os

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def main(model_path: str, test_dir: str):
    if not os.path.exists(test_dir):
        raise ValueError(f"Le dossier {test_dir} n'existe pas !")

    model = load_model(model_path)
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    test_dataset = test_datagen.flow_from_directory(
        os.path.dirname(test_dir),
        target_size=(150, 150),
        batch_size=32,
        class_mode="binary",
        shuffle=False,
    )

    print(f"Images trouvées : {test_dataset.samples}")
    print(f"Classes détectées : {test_dataset.class_indices}")

    if test_dataset.samples > 0:
        test_loss, test_acc = model.evaluate(test_dataset)
        print(f"Résultats : Accuracy = {test_acc:.4f}, Loss = {test_loss:.4f}")
    else:
        print("ERREUR : Aucune image trouvée dans le dossier de test.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/mon_modele_entraine.h5")
    parser.add_argument("--test-dir", default="data/converted/test/images")
    args = parser.parse_args()
    main(args.model, args.test_dir)
