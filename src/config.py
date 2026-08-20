"""
Configuration centrale du projet : classes détectées et paramètres de
génération de données synthétiques.

Repris tel quel de Drone_StockVision/config/settings.py.
"""

DATA_CONFIG = {
    "IMG_SIZE": 640,
    "NUM_IMAGES": 500,
    "SYNTHETIC_PATH": "../data/synthetic",
    "CLASSES": {
        0: {"name": "palette", "color": (80, 30, 10), "size_range": (80, 120)},
        1: {"name": "colis", "color": (0, 0, 255), "size_range": (30, 60)},
        2: {"name": "chariot", "color": (200, 100, 0), "size_range": (60, 100)},
    },
}
