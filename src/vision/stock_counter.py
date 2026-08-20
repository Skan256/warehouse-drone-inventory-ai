"""
Comptage de stock à partir d'un modèle Keras binaire entraîné
(voir src/training/train_cnn_classifier.py).

CORRECTIF appliqué par rapport au script original (Drone_StockVision) :
la variable globale `stock_count` était utilisée sans jamais être initialisée,
ce qui provoquait un NameError dès le premier appel. Elle est maintenant
initialisée explicitement ci-dessous.
"""
from tensorflow.keras.models import load_model
import cv2
import numpy as np

MODEL_PATH = "models/mon_modele_entraine.h5"

model = load_model(MODEL_PATH)

# Correctif : initialisation explicite (absente dans le script original).
stock_count = {0: 0, 1: 0}


def count_stock(frame, confidence_thresh=0.7):
    """Classe une frame et incrémente le compteur de la classe prédite.

    Known limitation : le modèle actuel est un classifieur binaire
    (une frame = une classe), pas un détecteur multi-objets. Il ne peut
    donc pas compter plusieurs objets différents visibles simultanément
    dans une même image — voir le README pour la piste d'amélioration
    (passer à un détecteur YOLO, cf. src/training/train_yolo.py).
    """
    resized = cv2.resize(frame, (150, 150))
    normalized = resized / 255.0
    input_tensor = np.expand_dims(normalized, axis=0)

    pred = model.predict(input_tensor, verbose=0)[0]
    class_id = int(pred > 0.5)  # Adaptez selon vos classes

    stock_count[class_id] += 1

    cv2.putText(
        frame, f"Stock: {stock_count}", (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
    )

    return stock_count, frame
