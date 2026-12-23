"""Calcul de la direction du regard à partir des landmarks MediaPipe.

Reconstruit à partir du compte rendu du TP7 (Introduction à l'IA).
Landmarks utilisés (œil gauche) :
- 468 : centre de l'iris (nécessite refine_landmarks=True)
- 33  : coin extérieur de l'œil
- 133 : coin intérieur de l'œil
"""
import numpy as np

IRIS_CENTER = 468
EYE_OUTER = 33
EYE_INNER = 133


def _point(landmark):
    """Accepte un landmark MediaPipe (x, y) ou un tuple (x, y)."""
    if hasattr(landmark, "x"):
        return np.array([landmark.x, landmark.y], dtype=float)
    return np.array(landmark[:2], dtype=float)


def compute_actual_eye_gaze(landmarks):
    """Retourne (centre de l'œil, vecteur de regard normalisé).

    Le vecteur est l'écart de l'iris par rapport au centre de l'œil,
    divisé par la largeur de l'œil : le résultat ne dépend donc pas
    de la distance entre le visage et la caméra.
    """
    iris = _point(landmarks[IRIS_CENTER])
    outer = _point(landmarks[EYE_OUTER])
    inner = _point(landmarks[EYE_INNER])

    eye_axis = inner - outer
    eye_center = (outer + inner) / 2.0
    width = np.linalg.norm(eye_axis)
    if width == 0:
        return eye_center, np.zeros(2)
    gaze_offset = iris - eye_center
    return eye_center, gaze_offset / width


def classify_gaze(gaze_x, left_threshold=-0.2, right_threshold=0.2):
    """Classe la direction horizontale : Left, Center ou Right."""
    if gaze_x < left_threshold:
        return "Left"
    if gaze_x > right_threshold:
        return "Right"
    return "Center"
