"""
Traitement vidéo temps réel (webcam ou flux RTSP) avec comptage de stock.

Known limitation : le script original appelait une fonction
`send_to_dashboard()` qui n'existait nulle part dans le projet — aucune
intégration dashboard/API n'a jamais été implémentée. Plutôt que
d'inventer une intégration non vérifiée, cette version journalise le
résultat localement (log) et documente clairement le point à faire.
Voir la Roadmap du README pour brancher un vrai dashboard.
"""
import logging

import cv2

from stock_counter import count_stock

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


def _log_stock_update(stock_data):
    """Remplace l'appel original à send_to_dashboard() (jamais implémenté
    dans le projet source). Known limitation : pas de vraie intégration
    dashboard/API à ce stade."""
    logger.info("Stock update: %s", stock_data)


def process_stream(camera_url: str = 0):
    """camera_url : 0 pour la webcam locale, ou une URL RTSP (ex.
    'rtsp://drone_ip:554') pour un flux drone."""
    cap = cv2.VideoCapture(camera_url)
    if not cap.isOpened():
        logger.error("Impossible d'ouvrir la source vidéo: %s", camera_url)
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        stock_data, annotated_frame = count_stock(frame)
        _log_stock_update(stock_data)

        cv2.imshow("Drone View", annotated_frame)
        if cv2.waitKey(1) == 27:  # Échap pour quitter
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    process_stream(0)
