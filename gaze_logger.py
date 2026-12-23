"""Enregistrement des données du regard dans un fichier CSV."""
import csv
import os

FIELDNAMES = ["Frame", "Gaze_X", "Gaze_Y", "Fixation", "Side"]
FIXATION_THRESHOLD = 0.05


def init_csv(path="gaze_data.csv"):
    """Crée le fichier CSV avec ses en-têtes au démarrage."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=FIELDNAMES).writeheader()
    return path


def append_gaze_data(path, frame, gaze_x, gaze_y, side):
    """Ajoute une ligne pour la frame traitée.

    Fixation vaut True quand le regard bouge à peine : abs(Gaze_X) < 0.05.
    """
    fixation = abs(gaze_x) < FIXATION_THRESHOLD
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "Frame": frame,
            "Gaze_X": round(float(gaze_x), 4),
            "Gaze_Y": round(float(gaze_y), 4),
            "Fixation": fixation,
            "Side": side,
        })
    return fixation
