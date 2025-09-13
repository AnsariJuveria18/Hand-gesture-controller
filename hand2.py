import cv2
import numpy as np
import mediapipe as mp
import pyautogui
import time
import math
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, static_image_mode=False)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5, static_image_mode=False)

# Audio interface
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = cast(interface, POINTER(IAudioEndpointVolume))
min_vol, max_vol = volume.GetVolumeRange()[:2]

# Constants
GESTURE_THRESHOLD = 0.1
SCROLL_SENSITIVITY = 15

GENIE_RESPONSES = {
    'volume': ["Your wish is my command!", "Volume adjusted, master!", "As you command..."],
    'tab': ["Switching realms!", "To another dimension!", "Your wish changes the world!"],
    'scroll': ["Rising up!", "Descending down!", "Moving through the sands of time!"],
    'click': ["Poof! It is done!", "Your wish is granted!", "Command executed!"]
}

def calculate_distance(p1, p2):
    return math.sqrt((p2.x - p1.x) ** 2 + (p2.y - p1.y) ** 2)

def recognize_gestures(hand_landmarks):
    thumb = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    index = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    middle = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    ring = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    pinky = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]

    d1 = calculate_distance(thumb, index)
    d2 = calculate_distance(thumb, middle)
    d3 = calculate_distance(thumb, ring)
    d4 = calculate_distance(thumb, pinky)

    if d1 < GESTURE_THRESHOLD and d2 > GESTURE_THRESHOLD:
        return "volume_control"
    elif d1 < GESTURE_THRESHOLD and d2 < GESTURE_THRESHOLD:
        return "tab_switch"
    elif all(d > GESTURE_THRESHOLD for d in [d1, d2, d3, d4]):
        return "scroll"
    elif d1 > GESTURE_THRESHOLD and d2 < GESTURE_THRESHOLD:
        return "click"
    return None

def draw_face_landmarks(image, face_landmarks):
    for landmark in face_landmarks.landmark:
        x, y = int(landmark.x * image.shape[1]), int(landmark.y * image.shape[0])
        cv2.circle(image, (x, y), 1, (255, 215, 0), -1)

def display_genie_message(image, message):
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(message, font, 0.7, 2)[0]
    text_x = (image.shape[1] - text_size[0]) // 2
    cv2.putText(image, message, (text_x, 30), font, 0.7, (255, 215, 0), 2, cv2.LINE_AA)

def main():
    cap = cv2.VideoCapture(0)
    last_action_time = 0
    current_message = ""
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.flip(frame, 1)
        small_image = cv2.resize(image, (320, 240))  # Reduce size for faster processing
        rgb_image = cv2.cvtColor(small_image, cv2.COLOR_BGR2RGB)

        # Process hand
        hand_results = hands.process(rgb_image)
        hand_landmarks = hand_results.multi_hand_landmarks[0] if hand_results.multi_hand_landmarks else None

        # Process face landmarks every 5 frames only to reduce lag
        face_landmarks = None
        if frame_count % 5 == 0:
            face_results = face_mesh.process(rgb_image)
            face_landmarks = face_results.multi_face_landmarks[0] if face_results.multi_face_landmarks else None

        if face_landmarks:
            draw_face_landmarks(image, face_landmarks)

        if hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            
            gesture = recognize_gestures(hand_landmarks)
            thumb = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            index = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]

            if gesture == "volume_control":
                distance = calculate_distance(thumb, index)
                print(f'distance is:{distance}')
                vol = np.interp(distance, [0.01, 0.05], [min_vol, max_vol])
                vol = np.clip(vol, min_vol, max_vol)
                volume.SetMasterVolumeLevel(vol, None)


                if time.time() - last_action_time > 1:
                    current_message = np.random.choice(GENIE_RESPONSES['volume'])
                    last_action_time = time.time()

            elif gesture == "tab_switch":
                if time.time() - last_action_time > 1:
                    pyautogui.hotkey("alt", "tab")
                    current_message = np.random.choice(GENIE_RESPONSES['tab'])
                    last_action_time = time.time()

            elif gesture == "scroll":
                middle = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
                scroll_amt = (middle.y - thumb.y) * SCROLL_SENSITIVITY
                pyautogui.scroll(int(scroll_amt))
                if time.time() - last_action_time > 1:
                    current_message = np.random.choice(GENIE_RESPONSES['scroll'])
                    last_action_time = time.time()

            elif gesture == "click":
                if time.time() - last_action_time > 1:
                    pyautogui.click()
                    current_message = np.random.choice(GENIE_RESPONSES['click'])
                    last_action_time = time.time()

        # Display message
        if current_message and time.time() - last_action_time < 2:
            display_genie_message(image, current_message)
        else:
            current_message = ""

        # Show command tips
        cv2.putText(image, "Gesture Commands:", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(image, "Thumb+Index: Volume", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(image, "Thumb+Index+Middle: Switch Tab", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(image, "Open Hand: Scroll", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(image, "Thumb+Middle: Click", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow('Genie Controller', image)

        frame_count += 1
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
