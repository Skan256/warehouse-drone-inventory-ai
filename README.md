# Warehouse Drone Inventory AI

## Overview

Projet de comptage automatisé de stock d'entrepôt (palettes, chariots, colis) par vision par ordinateur, dans une optique de survol par drone. Ce dépôt fusionne deux dossiers du projet original (`Drone_Software` et `Drone_StockVision`) qui exploraient deux approches différentes du même objectif :

1. Un **détecteur YOLO** entraîné sur un vrai dataset d'entrepôt (Roboflow, 6 classes).
2. Un **classifieur CNN** plus simple, couplé à un contrôleur de vol pour drone Tello.

**Aucune des deux approches n'a été menée jusqu'à un modèle final validé** — voir [Project Status](#project-status) pour le détail honnête de ce qui fonctionne.

## Features

- `src/training/train_yolo.py` : entraînement YOLOv8 sur le dataset d'entrepôt.
- `src/training/convert_coco_to_yolo.py` : conversion d'annotations COCO (export Roboflow) vers le format YOLO.
- `src/training/check_dataset_paths.py` : vérification de la structure du dataset avant entraînement.
- `src/training/split_dataset.py` : répartition aléatoire d'une partie du jeu d'entraînement vers un jeu de validation.
- `src/training/train_cnn_classifier.py` : entraînement d'un classifieur CNN binaire plus léger (Keras).
- `src/training/evaluate_cnn.py` : évaluation du CNN sur un jeu de test.
- `src/training/generate_synthetic_data.py` : génération d'images synthétiques d'entrepôt avec labels YOLO.
- `src/vision/stock_counter.py` : comptage de stock à partir du CNN entraîné.
- `src/vision/realtime_processor.py` : traitement vidéo temps réel (webcam ou flux RTSP) avec comptage.
- `src/drone/flight_controller.py` : mission de vol automatisée pour drone DJI Tello (via `djitellopy`).

## Architecture

```
┌─────────────────────┐      ┌──────────────────────┐
│ Dataset Roboflow     │      │ Images synthétiques   │
│ (6 classes entrepôt) │      │ (generate_synthetic)  │
└──────────┬───────────┘      └──────────┬───────────┘
           │                             │
    convert_coco_to_yolo.py       train_cnn_classifier.py
           │                             │
     train_yolo.py                mon_modele_entraine.h5
           │                             │
     (best.pt attendu)          src/vision/stock_counter.py
                                          │
                                 src/vision/realtime_processor.py
                                          │
                                 src/drone/flight_controller.py
                                    (mission Tello)
```

Les deux chaînes (YOLO et CNN) sont **indépendantes** — le projet original ne les a jamais reliées en une seule pipeline.

## Technologies

- Python 3.10+
- [Ultralytics YOLOv8](https://docs.ultralytics.com/) (détection d'objets)
- TensorFlow / Keras (classifieur CNN)
- OpenCV (traitement vidéo)
- [djitellopy](https://github.com/damiafuentes/DJITelloPy) (pilotage drone DJI Tello)

## Results

Résultats **réellement vérifiés** en auditant le projet source :

- Dataset Roboflow réel et pertinent : **1014 images, 6 classes** (`box-pallet-wooden`, `forklift`, `pallet`, `pallet_truck`, `small_load_carrier`, `stillage`).
- **12 tentatives d'entraînement YOLO** (dossiers `dataset`/`dataset2-5`, `warehouse_counter`/`2-3`, `warehouse_model`/`2-4`) ont été lancées dans `Drone_Software`. **Aucune n'a produit de poids sauvegardés** (dossiers `weights/` vides à chaque fois) — chaque entraînement a été interrompu avant la fin.
- **Une 13ᵉ tentative, distincte, a réellement abouti à des métriques mesurées** : un entraînement YOLOv8n de 5 epochs sur un second export du même type de dataset (5 des 6 classes ci-dessus, ~10 600 images d'entraînement / ~1000 de validation, sur CPU) a produit des résultats complets et cohérents, disponibles dans [`examples/train_results_5_epochs.csv`](examples/train_results_5_epochs.csv) :

  | epoch | precision | recall | mAP50 | mAP50-95 |
  |---|---|---|---|---|
  | 1 | 0.317 | 0.295 | 0.246 | 0.096 |
  | 5 | 0.553 | 0.398 | 0.450 | 0.185 |

  Les métriques progressent de façon cohérente sur les 5 epochs (c'est le seul résultat d'entraînement réellement vérifiable dans tout l'audit des projets drone). **Mais l'entraînement s'arrête après seulement 5 epochs** (largement insuffisant pour un modèle de production — généralement 50-300 epochs) et les poids (`best.pt`) issus de ce run n'ont pas été retrouvés, seul le fichier de métriques `results.csv` a été conservé.
- Le classifieur CNN (`train_cnn_classifier.py`), lui, **a bien produit un modèle sauvegardé** (`mon_modele_entraine.h5`, ~127 Mo). Aucune métrique de précision n'a en revanche été retrouvée pour ce modèle.
- Aucune démonstration vidéo ni capture d'écran de détection fonctionnelle n'a été retrouvée.

**En résumé : un bon dataset, une architecture claire, et une preuve chiffrée qu'un entraînement YOLO progresse correctement sur ce cas d'usage — mais aucun modèle final entraîné suffisamment longtemps, sauvegardé et évalué.**

## Installation

```bash
git clone <url-du-repo>
cd warehouse-drone-inventory-ai
python3 -m venv venv
source venv/bin/activate  # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# 1. Obtenir le dataset (voir "Datasets & modèles" ci-dessous), puis convertir les annotations
python src/training/convert_coco_to_yolo.py --json data/dataset/valid/_annotations.coco.json --output data/converted/valid
python src/training/check_dataset_paths.py

# 2a. Entraîner un détecteur YOLO (piste principale, jamais menée à terme dans le projet original)
python src/training/train_yolo.py

# 2b. OU entraîner le classifieur CNN plus simple (piste secondaire, déjà entraînée une fois)
python src/training/train_cnn_classifier.py
python src/training/evaluate_cnn.py --model models/mon_modele_entraine.h5 --test-dir data/converted/test/images

# 3. Comptage vidéo temps réel avec le CNN (nécessite un modèle entraîné dans models/)
python src/vision/realtime_processor.py

# 4. Mission drone Tello (nécessite un vrai drone DJI Tello connecté)
python src/drone/flight_controller.py
```

## Tests

```bash
pip install pytest pyyaml
pytest tests/
```

Vérifié : les tests unitaires (config + `dataset.yaml`) passent (3/3), et l'ensemble des fichiers Python du dépôt compile sans erreur de syntaxe (`python -m py_compile`) — y compris `flight_controller.py`, dont la version originale contenait une erreur de syntaxe bloquante (voir Bugs corrigés). Les scripts d'entraînement et de vision n'ont **pas** été exécutés de bout en bout ici (nécessitent GPU, dataset complet ou caméra/drone physique).

## Project Status

**Prototype / In development** — à ne pas présenter comme un produit fini :

- ✅ Code syntaxiquement valide, dataset pertinent, architecture claire.
- ⚠️ Aucun modèle YOLO entraîné et validé (12 tentatives infructueuses dans le projet source).
- ⚠️ Le CNN entraîné existe mais n'a pas été évalué formellement.
- ⚠️ `flight_controller.py` et `realtime_processor.py` ne sont pas réellement interopérables (voir Known limitation ci-dessous) et n'ont pas été testés avec un vrai drone.
- ❌ Le dashboard (`data/synthetic`, `dashboard/`) mentionné dans le projet original était vide/non implémenté — non repris ici.

## Bugs corrigés

1. **`flight_controller.py`** : le script original contenait `while battery > 20%:`, une erreur de syntaxe Python (variable `battery` non définie, `20%` non valide). **Corrigé** : remplacé par `while drone.get_battery() > min_battery_pct:` (API réelle de djitellopy). Vérifié : le fichier compile désormais sans erreur.
2. **`stock_counter.py`** : la variable globale `stock_count` était utilisée sans jamais être initialisée (`NameError` garanti au premier appel). **Corrigé** : initialisation explicite `stock_count = {0: 0, 1: 0}`.
3. **`realtime_processor.py`** : appelait une fonction `send_to_dashboard()` qui n'existait nulle part dans le projet. **Non "corrigé" au sens d'une vraie intégration** (aucune spécification d'origine à vérifier) — remplacé par un simple log local, avec le point clairement marqué comme *Known limitation* dans le code et ci-dessous.

### Known limitations (non corrigées, car non vérifiables sans plus d'informations ou de matériel)

- `flight_controller.py` appelle `process_stream(drone.get_frame_read())`, mais `process_stream()` attend une source compatible `cv2.VideoCapture` (webcam/RTSP), pas l'objet `BackgroundFrameRead` renvoyé par djitellopy. Ces deux modules n'ont jamais été réellement branchés ensemble dans le projet source ; le pont entre les deux reste à écrire et à tester sur un vrai drone.
- Aucune intégration dashboard réelle (`send_to_dashboard`) n'existait dans le projet source — à construire si besoin.
- `flight_controller.py` n'a pas pu être testé avec un vrai drone Tello (matériel non disponible pour cet audit).

## Datasets & modèles

Ce dépôt **ne contient ni images, ni modèles entraînés** (trop volumineux) :

- **Dataset** : "warehouse management" sur Roboflow Universe (1014 images, 6 classes). Vérifie la licence exacte sur la page du dataset avant toute réutilisation, puis place l'export COCO dans `data/dataset/` et lance `convert_coco_to_yolo.py`.
- **Modèle CNN** (`mon_modele_entraine.h5`, ~127 Mo) : non inclus. Relance `train_cnn_classifier.py` pour le régénérer (nécessite le dataset converti).
- **Poids YOLO** : aucun poids entraîné n'existe à ce jour (voir Results) — `train_yolo.py` télécharge automatiquement les poids pré-entraînés `yolov8n.pt` (Ultralytics) comme point de départ.

Si le volume de données/modèles à versionner augmente, **Git LFS serait pertinent** — à proposer/valider avant toute mise en place.

## Roadmap

- [ ] Mener un entraînement YOLO complet jusqu'à obtenir des poids sauvegardés et des métriques (mAP, précision, rappel).
- [ ] Évaluer formellement le CNN existant sur un vrai jeu de test.
- [ ] Faire le pont technique entre `flight_controller.py` et `realtime_processor.py` (lecture de frames djitellopy) et le tester sur un vrai Tello.
- [ ] Choisir une seule approche (YOLO ou CNN) une fois les deux évaluées, plutôt que de maintenir les deux en parallèle.
- [ ] Implémenter une vraie intégration dashboard si le besoin est confirmé.

## Security

- Aucun secret, clé API ou identifiant n'est présent dans ce dépôt.
- Tous les chemins absolus Windows (`C:\Users\Skand\...`) du projet original ont été remplacés par des chemins relatifs ou des arguments de ligne de commande.
