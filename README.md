# Suivi du regard et détection d'émotions en temps réel

Projet de vision par ordinateur réalisé dans le cadre du **TP7 — Introduction
à l'Intelligence Artificielle** (École Supérieure de Technologie de Tétouan).

Le système analyse, via une caméra, l'attention visuelle et les émotions
faciales en temps réel, dans le contexte de la détection de comportements
liés à l'autisme.

## Fonctionnalités

- Reconnaissance d'émotions faciales en temps réel par un CNN pré-entraîné
  TensorFlow/Keras (jeu FER2013, entrée 48×48 en niveaux de gris).
- Estimation de la direction du regard (gauche / centre / droite) avec
  MediaPipe Face Mesh (`refine_landmarks=True`, landmark 468 = iris).
- Visualisation en direct des landmarks, des statistiques du regard
  (barres proportionnelles) et du FPS.
- Enregistrement des données comportementales dans un fichier CSV
  (`Frame, Gaze_X, Gaze_Y, Fixation, Side`) pour analyse ultérieure.
- Affichage optionnel de la pose du corps (MediaPipe Holistic).

## Architecture

| Fichier | Rôle |
|---|---|
| `main_tracker.py` | Script principal : capture vidéo, traitement, affichage |
| `gaze_tracker_utils.py` | Calcul du vecteur de regard normalisé |
| `gaze_visualizer.py` | Barre de statistiques du regard |
| `gaze_logger.py` | Enregistrement CSV des données du regard |

Seuils utilisés : fixation si `abs(Gaze_X) < 0.05`, direction gauche si
`Gaze_X < -0.2`, droite si `Gaze_X > 0.2`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

Placez le modèle d'émotions pré-entraîné sous le nom `emotion_model.h5`
à la racine du projet (ou précisez son chemin avec `--model`), puis :

```bash
python main_tracker.py
```

Sans fichier de modèle, le suivi du regard fonctionne seul et l'émotion
affiche `N/A`.

Touches : `f` visage, `p` pose, `c` tout masquer, `q` quitter.

## Technologies

Python, OpenCV, MediaPipe, TensorFlow/Keras, NumPy.

## Tests

```bash
python -m pytest tests/
```
