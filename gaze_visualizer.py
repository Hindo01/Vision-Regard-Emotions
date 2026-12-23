"""Barre de statistiques du regard dessinée sur la frame OpenCV."""
import cv2

COLORS = {"Left": (255, 180, 0), "Center": (0, 200, 0), "Right": (0, 120, 255)}
BAR_MAX_WIDTH = 300


def draw_gaze_bar(frame, counts, x=20, y=60):
    """Dessine une barre par direction, proportionnelle à son compteur.

    Largeur de chaque barre = (counts[label] / total) * 300 pixels.
    Si total vaut 0, on force total = 1 pour éviter la division par zéro.
    """
    total = sum(counts.values()) or 1
    for i, label in enumerate(["Left", "Center", "Right"]):
        count = counts.get(label, 0)
        width = int((count / total) * BAR_MAX_WIDTH)
        top = y + i * 35
        cv2.rectangle(frame, (x, top), (x + BAR_MAX_WIDTH, top + 22), (60, 60, 60), 1)
        if width > 0:
            cv2.rectangle(frame, (x, top), (x + width, top + 22), COLORS[label], -1)
        percent = 100.0 * count / total
        cv2.putText(frame, f"{label}: {count} ({percent:.0f}%)",
                    (x + BAR_MAX_WIDTH + 10, top + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame
