"""
Contrôleur de vol pour drone DJI Tello (via djitellopy), pour un survol
automatique d'entrepôt pendant que le comptage vidéo tourne.

CORRECTIF appliqué par rapport au script original (Drone_StockVision) :
le script original contenait `while battery > 20%:` — une erreur de
syntaxe Python (`battery` n'était jamais défini, et `20%` seul n'est pas
une expression valide). Ce fichier ne pouvait donc pas s'exécuter tel
quel. Correction : utilisation de `drone.get_battery()` (API réelle de
djitellopy) comme condition d'arrêt.

Known limitation (héritée du script original, non corrigée ici car non
vérifiable sans matériel) : `process_stream()` (voir
src/vision/realtime_processor.py) attend une URL/index compatible
`cv2.VideoCapture` (webcam locale ou flux RTSP), alors que
`drone.get_frame_read()` de djitellopy renvoie un objet
`BackgroundFrameRead`, pas une URL. Ces deux modules n'ont donc jamais
été réellement branchés ensemble dans le projet source. Faire le pont
entre les deux (lire les frames via `drone.get_frame_read().frame` dans
une boucle dédiée plutôt que via `cv2.VideoCapture`) est documenté comme
prochaine étape dans la Roadmap du README plutôt que fabriqué ici sans
pouvoir le tester sur un vrai drone.

Autre limitation : ce fichier n'a pas pu être testé avec un vrai drone
Tello (matériel non disponible dans cet environnement). À tester en
conditions réelles avant tout vol.
"""
from djitellopy import Tello

from vision.realtime_processor import process_stream


def start_mission(min_battery_pct: int = 20):
    drone = Tello()
    drone.connect()
    drone.streamon()
    drone.takeoff()
    drone.move_up(100)  # Hauteur optimale pour la caméra

    try:
        while drone.get_battery() > min_battery_pct:
            process_stream(drone.get_frame_read())
            drone.rotate_clockwise(30)  # Balayage progressif
    finally:
        drone.land()


if __name__ == "__main__":
    start_mission()
