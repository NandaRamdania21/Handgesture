import cv2
import mediapipe as mp
from gtts import gTTS
import pygame
import threading
import time
import os
import warnings

warnings.filterwarnings("ignore")

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands


# --- Play audio (English aesthetic TTS) ---
def play_audio(text):
    filename = f"voice_{text[:10].replace(' ', '_').lower()}.mp3"
    tts = gTTS(text=text, lang='en')   # <-- English voice
    tts.save(filename)

    pygame.mixer.init()
    pygame.mixer.music.load(filename)
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        time.sleep(0.1)

    pygame.mixer.quit()
    os.remove(filename)


# --- Gesture detection ---
def detect_gesture(landmarks):
    thumb_tip = landmarks.landmark[4].y
    index_tip = landmarks.landmark[8].y
    middle_tip = landmarks.landmark[12].y
    ring_tip = landmarks.landmark[16].y
    pinky_tip = landmarks.landmark[20].y

    thumb_base = landmarks.landmark[2].y
    index_base = landmarks.landmark[5].y

    # Gesture 1 → tangan terbuka
    if (thumb_tip < thumb_base and index_tip < index_base and 
        middle_tip < index_base and ring_tip < index_base and pinky_tip < index_base):
        return "Hi everyone, I hope your day feels light and kind."

    # Gesture 2 → telunjuk tegak
    if (index_tip < index_base and middle_tip > index_base and 
        ring_tip > index_base and pinky_tip > index_base):
        return "Allow me to introduce myself."

    # Gesture 3 → nama
    if (index_tip > index_base and middle_tip > index_base and 
        ring_tip > index_base and pinky_tip > index_base):
        return "I'm Nanda Ramdania, great to meet you."

    # Gesture 4 → love sign
    if (index_tip < index_base and pinky_tip < index_base and 
        middle_tip > index_base and ring_tip > index_base):
        return "Thank you for being here with me."

    return None


# --- Colors aesthetic pastel ---
gesture_colors = {
    "Hi everyone, I hope your day feels light and kind.": (255, 180, 200),  # soft pink
    "Allow me to introduce myself.": (200, 220, 255),                      # baby blue
    "I'm Nanda Ramdania, great to meet you.": (210, 255, 210),             # mint green
    "Thank you for being here with me.": (240, 200, 255)                   # lavender
}


# --- MAIN PROGRAM ---
cap = cv2.VideoCapture(0)

last_gesture = None
last_time = 0

with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb_frame)

        gesture = None
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                gesture = detect_gesture(hand_landmarks)

        if gesture:
            color = gesture_colors.get(gesture, (255, 255, 255))
            font = cv2.FONT_HERSHEY_SIMPLEX

            x, y = 50, 80

            # Shadow biar aesthetic
            cv2.putText(frame, gesture, (x+2, y+2), font, 0.8, (0, 0, 0), 3, cv2.LINE_AA)

            # Teks utama
            cv2.putText(frame, gesture, (x, y), font, 0.8, color, 2, cv2.LINE_AA)

            # Mainkan audio hanya jika gesture baru
            if gesture != last_gesture and time.time() - last_time > 2:
                threading.Thread(target=play_audio, args=(gesture,)).start()
                last_gesture = gesture
                last_time = time.time()

        cv2.imshow("Aesthetic Hand Gesture Recognition", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC untuk keluar
            break

cap.release()
cv2.destroyAllWindows()
