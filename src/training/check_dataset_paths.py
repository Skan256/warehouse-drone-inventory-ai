"""
Petit utilitaire de diagnostic : vérifie que les dossiers attendus du
dataset converti (train/valid + images) existent bien avant de lancer un
entraînement.

Repris de Drone_Software/check_paths.py, chemin absolu Windows remplacé
par un chemin relatif.
"""
import os

BASE_PATH = "data/converted"


def check_dir(path):
    if os.path.exists(path):
        print(f"✅ {path} existe")
        print(f"   Contenu: {os.listdir(path)}")
    else:
        print(f"❌ {path} N'EXISTE PAS")


if __name__ == "__main__":
    print("=== Vérification des chemins ===")
    check_dir(os.path.join(BASE_PATH, "train"))
    check_dir(os.path.join(BASE_PATH, "train/images"))
    check_dir(os.path.join(BASE_PATH, "valid"))
    check_dir(os.path.join(BASE_PATH, "valid/images"))
