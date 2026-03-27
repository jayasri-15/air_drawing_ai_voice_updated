import cv2
import mediapipe as mp
import numpy as np
import speech_recognition as sr

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

canvas = np.zeros((480, 640, 3), dtype=np.uint8)

color = (255, 255, 255)
brush_size = 5
prev_x, prev_y = 0, 0

# ✨ Undo storage
strokes = []
current_stroke = []

# 🎤 Voice setup
recognizer = sr.Recognizer()

def get_voice_command():
    try:
        with sr.Microphone() as source:
            print("Listening...")
            audio = recognizer.listen(source, phrase_time_limit=2)
            text = recognizer.recognize_google(audio)
            print("You said:", text)
            return text.lower()
    except:
        return ""

# 📏 Distance function
def get_distance(x1, y1, x2, y2):
    return ((x2 - x1)**2 + (y2 - y1)**2) ** 0.5

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    # 🎨 Buttons
    cv2.rectangle(img, (0,0), (100,50), (0,0,255), -1)
    cv2.rectangle(img, (100,0), (200,50), (0,255,0), -1)
    cv2.rectangle(img, (200,0), (300,50), (255,0,0), -1)
    cv2.rectangle(img, (300,0), (400,50), (0,0,0), -1)

    cv2.putText(img, "RED", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(img, "GREEN", (110,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)
    cv2.putText(img, "BLUE", (210,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(img, "ERASE", (310,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            lm_list = []

            for id, lm in enumerate(hand.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((id, cx, cy))

            x1, y1 = lm_list[8][1], lm_list[8][2]
            x2, y2 = lm_list[6][1], lm_list[6][2]

            x3, y3 = lm_list[12][1], lm_list[12][2]
            x4, y4 = lm_list[10][1], lm_list[10][2]

            # ✋ Thumb
            thumb_x, thumb_y = lm_list[4][1], lm_list[4][2]

            # 📏 Brush size
            distance = get_distance(x1, y1, thumb_x, thumb_y)
            brush_size = int(np.interp(distance, [20, 200], [1, 20]))

            cv2.circle(img, (x1, y1), 10, (0,255,0), -1)

            # 🎨 Color selection
            if y1 < 50:
                prev_x, prev_y = 0, 0

                if 0 < x1 < 100:
                    color = (0,0,255)
                elif 100 < x1 < 200:
                    color = (0,255,0)
                elif 200 < x1 < 300:
                    color = (255,0,0)
                elif 300 < x1 < 400:
                    color = (0,0,0)

            else:
                index_up = y1 < y2
                middle_up = y3 < y4

                if index_up and not middle_up:
                    if prev_x != 0 and prev_y != 0:
                        current_stroke.append((prev_x, prev_y, x1, y1, color, brush_size))
                        cv2.line(canvas, (prev_x, prev_y), (x1, y1), color, brush_size)

                    prev_x, prev_y = x1, y1

                elif index_up and middle_up:
                    cv2.circle(canvas, (x1, y1), 20, (0,0,0), -1)
                    prev_x, prev_y = 0, 0

                else:
                    # Save stroke when drawing stops
                    if len(current_stroke) > 0:
                        strokes.append(current_stroke)
                        current_stroke = []

                    prev_x, prev_y = 0, 0

            mp_draw.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)

    else:
        prev_x, prev_y = 0, 0

    img = cv2.add(img, canvas)

    cv2.imshow("Air Drawing Advanced", img)

    key = cv2.waitKey(1)

    # 🎤 Voice
    if key == ord('v'):
        command = get_voice_command()

        if "red" in command:
            color = (0,0,255)
        elif "green" in command:
            color = (0,255,0)
        elif "blue" in command:
            color = (255,0,0)
        elif "erase" in command:
            color = (0,0,0)

    # ↩️ UNDO FEATURE
    elif key == ord('u'):
        if strokes:
            strokes.pop()

            canvas = np.zeros((480, 640, 3), dtype=np.uint8)

            for stroke in strokes:
                for (x1, y1, x2, y2, color, brush) in stroke:
                    cv2.line(canvas, (x1, y1), (x2, y2), color, brush)

    # 🧹 Clear
    elif key == ord('c'):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        strokes = []
        current_stroke = []

    # 💾 Save
    elif key == ord('s'):
        cv2.imwrite("drawing.png", canvas)

    # ❌ Exit
    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()               