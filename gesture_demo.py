import cv2
import mediapipe as mp
import pyttsx3
import threading
import math
import numpy as np

engine = pyttsx3.init()
engine.setProperty('rate', 150)
voice_lock = threading.Lock()

def speak_async(text):
    def run():
        with voice_lock:
            engine.say(text)
            engine.runAndWait()
    threading.Thread(target=run, daemon=True).start()


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)

cap = cv2.VideoCapture(0)

gestures = ["HELLO", "STOP", "YES", "NO", "THANK YOU", "LOVE", "PLEASE", "WATER", "GOOD", "BAD"]

def angle_between(p1, p2, p3):
    a = np.array([p1.x, p1.y])
    b = np.array([p2.x, p2.y])
    c = np.array([p3.x, p3.y])
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc)+1e-6)
    angle = np.arccos(np.clip(cos_angle, -1,1))
    return np.degrees(angle)

def detect_gesture(lm):
  
    angles = [
        angle_between(lm[0], lm[2], lm[4]),   # Thumb
        angle_between(lm[0], lm[6], lm[8]),   # Index
        angle_between(lm[0], lm[10], lm[12]), # Middle
        angle_between(lm[0], lm[14], lm[16]), # Ring
        angle_between(lm[0], lm[18], lm[20])  # Pinky
    ]
    
    thumb, index, middle, ring, pinky = angles

    if index > 160 and middle > 160 and ring > 160 and pinky > 160:
        return "HELLO"
    elif index < 60 and middle < 60 and ring < 60 and pinky < 60:
        return "YES"
    elif index < 60 and middle > 160:
        return "NO"
    elif index > 160 and middle > 160 and ring > 160 and pinky > 160 and thumb > 160:
        return "STOP"
    elif index > 160 and middle > 160 and ring < 60:
        return "THANK YOU"
    elif index < 60 and thumb < 60:
        return "LOVE"
    elif thumb > 160 and index < 60 and middle < 60 and ring < 60 and pinky < 60:
        return "PLEASE"
    elif index > 160 and middle < 60 and pinky < 60:
        return "WATER"
    elif thumb < 60 and index < 60:
        return "GOOD"
    else:
        return "BAD"

last_spoken = ""
current_gesture = ""
stable_count = 0
STABLE_FRAMES = 5

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    detected_gesture = ""

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            lm = hand.landmark
            detected_gesture = detect_gesture(lm)


    if detected_gesture and detected_gesture == current_gesture:
        stable_count += 1
    else:
        stable_count = 1
        current_gesture = detected_gesture

    if stable_count == STABLE_FRAMES and current_gesture != last_spoken:
        speak_async(current_gesture)
        last_spoken = current_gesture

    if current_gesture:
        cv2.putText(frame, f"Gesture: {current_gesture}", (30,60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

    cv2.imshow("Sign Language Interpreter", frame)
    if cv2.waitKey(1) & 0xFF == 27: 
        break

cap.release()
cv2.destroyAllWindows()
