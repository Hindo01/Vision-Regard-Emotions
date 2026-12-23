"""Suivi du regard et détection d'émotions faciales en temps réel.

TP7 — Introduction à l'Intelligence Artificielle (EST Tétouan).
Reconstruit à partir du compte rendu du TP.

- MediaPipe FaceMesh (refine_landmarks=True) : landmarks du visage et iris.
- MediaPipe Holistic : pose du corps (affichage optionnel).
- CNN pré-entraîné TensorFlow/Keras (.h5, FER2013, entrée 48x48 niveaux
  de gris) : classification des émotions. Si le fichier du modèle est
  absent, le suivi du regard fonctionne seul et l'émotion affiche "N/A".
- OpenCV : capture vidéo, traitement et affichage.

Touches : f = visage, p = pose, c = tout masquer, q = quitter.
"""
import argparse
import os
import time

import cv2
import mediapipe as mp
import numpy as np

from gaze_logger import append_gaze_data, init_csv
from gaze_tracker_utils import classify_gaze, compute_actual_eye_gaze
from gaze_visualizer import draw_gaze_bar

FIXATION_THRESHOLD = 0.05
LEFT_THRESHOLD = -0.2
RIGHT_THRESHOLD = 0.2
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def load_emotion_model(path):
    """Charge le CNN .h5 s'il existe, sinon retourne None."""
    if not path or not os.path.exists(path):
        print(f"[info] Modèle d'émotions introuvable ({path}) : suivi du regard seul.")
        return None
    from tensorflow.keras.models import load_model
    return load_model(path)


def predict_emotion(model, gray_roi):
    """Prédit l'émotion à partir d'une ROI en niveaux de gris."""
    if model is None or gray_roi.size == 0:
        return "N/A"
    face = cv2.resize(gray_roi, (48, 48)).astype("float32") / 255.0
    face = face.reshape(1, 48, 48, 1)
    scores = model.predict(face, verbose=0)[0]
    return EMOTIONS[int(np.argmax(scores)) % len(EMOTIONS)]


def face_roi(frame, landmarks):
    """Boîte englobante du visage à partir des landmarks."""
    h, w = frame.shape[:2]
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    x1, x2 = max(0, int(min(xs))), min(w, int(max(xs)))
    y1, y2 = max(0, int(min(ys))), min(h, int(max(ys)))
    return x1, y1, x2, y2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="emotion_model.h5",
                        help="Chemin du CNN pré-entraîné (.h5, FER2013)")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--csv", default="gaze_data.csv")
    args = parser.parse_args()

    model = load_emotion_model(args.model)
    init_csv(args.csv)

    mp_face_mesh = mp.solutions.face_mesh
    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils
    face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True,
                                      max_num_faces=1,
                                      min_detection_confidence=0.5,
                                      min_tracking_confidence=0.5)
    holistic = mp_holistic.Holistic(min_detection_confidence=0.5,
                                    min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Caméra introuvable.")

    counts = {"Left": 0, "Center": 0, "Right": 0}
    switch_count = 0
    previous_side = None
    frame_index = 0
    show_face = True
    show_pose = False
    prev_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        results = face_mesh.process(rgb)
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            if show_face:
                mp_drawing.draw_landmarks(
                    frame, results.multi_face_landmarks[0],
                    mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(
                        color=(0, 200, 0), thickness=1, circle_radius=1))

            x1, y1, x2, y2 = face_roi(frame, landmarks)
            emotion = predict_emotion(model, gray[y1:y2, x1:x2])

            _, gaze = compute_actual_eye_gaze(landmarks)
            side = classify_gaze(gaze[0], LEFT_THRESHOLD, RIGHT_THRESHOLD)
            counts[side] += 1
            if previous_side is not None and side != previous_side:
                switch_count += 1
            previous_side = side
            append_gaze_data(args.csv, frame_index, gaze[0], gaze[1], side)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(frame, f"Emotion: {emotion} | Gaze: {side}",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Switches: {switch_count}",
                        (20, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)

        if show_pose:
            pose_results = holistic.process(rgb)
            if pose_results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame, pose_results.pose_landmarks,
                    mp_holistic.POSE_CONNECTIONS)

        draw_gaze_bar(frame, counts)

        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 1e-6)
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.0f}", (frame.shape[1] - 110, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow("Gaze & Emotion Tracker", frame)
        frame_index += 1
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("f"):
            show_face = not show_face
        elif key == ord("p"):
            show_pose = not show_pose
        elif key == ord("c"):
            show_face = False
            show_pose = False

    cap.release()
    cv2.destroyAllWindows()
    print(f"Données du regard enregistrées dans {args.csv} ({frame_index} frames).")


if __name__ == "__main__":
    main()
