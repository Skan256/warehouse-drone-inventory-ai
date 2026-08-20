"""
Entraînement d'un classifieur CNN binaire simple (alternative plus légère
à YOLO, utilisée pour produire le modèle chargé par
src/vision/stock_counter.py).

Repris de Drone_Software/train_warehouse.py, avec les chemins rendus
relatifs. Approche volontairement simple (classification binaire par
image), à ne pas confondre avec la détection multi-objets de
train_yolo.py — voir le README pour la comparaison des deux approches.
"""
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

TRAIN_DIR = "data/converted/train"
VALIDATION_DIR = "data/converted/valid"
MODEL_OUTPUT = "models/mon_modele_entraine.h5"


def main():
    train_datagen = ImageDataGenerator(rescale=1.0 / 255)
    validation_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR, target_size=(150, 150), batch_size=32, class_mode="binary"
    )
    validation_generator = validation_datagen.flow_from_directory(
        VALIDATION_DIR, target_size=(150, 150), batch_size=32, class_mode="binary"
    )

    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu", input_shape=(150, 150, 3)),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    model.fit(
        train_generator,
        steps_per_epoch=100,
        epochs=10,
        validation_data=validation_generator,
        validation_steps=50,
    )

    model.save(MODEL_OUTPUT)
    print(f"Entraînement terminé. Modèle sauvegardé sous '{MODEL_OUTPUT}'.")


if __name__ == "__main__":
    main()
