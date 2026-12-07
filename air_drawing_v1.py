import cv2
import mediapipe as mp
import numpy as np
import speech_recognition as sr
import math
import time

# ================= CAMERA SETUP =================
WIDTH, HEIGHT = 640, 480


def open_camera():
    # Try common Windows camera backends and indexes
    for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
        for camera_index in [0, 1, 2]:
            camera = cv2.VideoCapture(camera_index, backend)

            if not camera.isOpened():
                camera.release()
                continue

            camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Wait for a valid frame
            for _ in range(15):
                success, frame = camera.read()

                if success and frame is not None and frame.size > 0:
                    print(f"Camera opened successfully: index {camera_index}")
                    return camera

                time.sleep(0.1)

            camera.release()

    raise RuntimeError(
        "Cannot capture camera frames. Close other camera apps and check "
        "Windows Settings > Privacy & security > Camera."
    )


cap = open_camera()

# ================= MEDIAPIPE SETUP =================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ================= DRAWING SETTINGS =================
canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

color = (0, 0, 255)
brush_size = 5

prev_x = None
prev_y = None
smooth_x = None
smooth_y = None

SMOOTHING = 0.65

strokes = []
current_stroke = []

recognizer = sr.Recognizer()

# Set to a microphone index printed at startup if the default microphone
# is not the microphone you want. Keep None to use the Windows default.
MIC_DEVICE_INDEX = None

# Text displayed on the webcam window for voice feedback
voice_message = "Press V for voice command"


# ================= MICROPHONE CHECK =================
def show_microphones():
    print("\nAvailable microphones:")
    try:
        microphone_names = sr.Microphone.list_microphone_names()

        if not microphone_names:
            print("No microphones were found by SpeechRecognition.")
            return

        for index, name in enumerate(microphone_names):
            print(f"{index}: {name}")

        print("Using Windows default microphone." if MIC_DEVICE_INDEX is None
              else f"Using microphone index {MIC_DEVICE_INDEX}.")
    except Exception as error:
        print("Could not list microphones:", error)


# ================= HELPER FUNCTIONS =================
def get_distance(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)


def reset_tracking():
    global prev_x, prev_y, smooth_x, smooth_y
    prev_x = prev_y = None
    smooth_x = smooth_y = None


def finish_stroke():
    global current_stroke

    if current_stroke:
        strokes.append(current_stroke.copy())
        current_stroke = []


def draw_smooth_line(image, x1, y1, x2, y2, ink, thickness):
    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
    thickness = max(1, int(thickness))
    radius = max(1, thickness // 2)

    cv2.line(
        image, (x1, y1), (x2, y2),
        ink, thickness, cv2.LINE_AA
    )

    cv2.circle(
        image, (x1, y1), radius, ink, -1, cv2.LINE_AA
    )

    cv2.circle(
        image, (x2, y2), radius, ink, -1, cv2.LINE_AA
    )


def redraw_canvas():
    global canvas
    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    for stroke in strokes:
        for x1, y1, x2, y2, ink, thickness in stroke:
            draw_smooth_line(
                canvas, x1, y1, x2, y2, ink, thickness
            )


def get_voice_command():
    try:
        # Use the selected microphone index, or Windows default if None.
        with sr.Microphone(device_index=MIC_DEVICE_INDEX) as source:
            print("Listening... Speak now.")

            # Calibrate for surrounding room noise before listening.
            recognizer.adjust_for_ambient_noise(source, duration=1)

            print("Microphone energy threshold:", recognizer.energy_threshold)

            audio = recognizer.listen(
                source,
                timeout=10,
                phrase_time_limit=5
            )

        print("Audio captured. Converting speech to text...")
        command = recognizer.recognize_google(audio).lower().strip()
        print("You said:", command)
        return command

    except sr.WaitTimeoutError:
        print("No speech detected before timeout. Press V and speak immediately.")
        return ""

    except sr.UnknownValueError:
        print("Speech was captured, but Google could not understand it.")
        return ""

    except sr.RequestError as error:
        print("Google speech service/network error:", error)
        return ""

    except OSError as error:
        print("Microphone/device error:", error)
        return ""

    except Exception as error:
        print("Voice command unavailable:", error)
        return ""


def clear_canvas():
    global canvas, strokes, current_stroke

    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    strokes = []
    current_stroke = []
    reset_tracking()


# Print microphone information once when the project starts.
show_microphones()


# ================= MAIN LOOP =================
try:
    while True:
        # Always validate the camera frame before processing it
        success, img = cap.read()

        if not success or img is None or img.size == 0:
            print("Camera frame unavailable. Reconnecting...")
            cap.release()
            time.sleep(0.5)

            try:
                cap = open_camera()
                reset_tracking()
                continue
            except RuntimeError as error:
                print(error)
                break

        img = cv2.flip(img, 1)
        img = cv2.resize(img, (WIDTH, HEIGHT))

        # ================= TOOLBAR =================
        cv2.rectangle(img, (0, 0), (100, 50), (0, 0, 255), -1)
        cv2.rectangle(img, (100, 0), (200, 50), (0, 255, 0), -1)
        cv2.rectangle(img, (200, 0), (300, 50), (255, 0, 0), -1)
        cv2.rectangle(img, (300, 0), (400, 50), (0, 0, 0), -1)

        cv2.putText(
            img, "RED", (10, 32),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (255, 255, 255), 2, cv2.LINE_AA
        )

        cv2.putText(
            img, "GREEN", (105, 32),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58,
            (0, 0, 0), 2, cv2.LINE_AA
        )

        cv2.putText(
            img, "BLUE", (208, 32),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (255, 255, 255), 2, cv2.LINE_AA
        )

        cv2.putText(
            img, "ERASE", (305, 32),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58,
            (255, 255, 255), 2, cv2.LINE_AA
        )

        # ================= HAND TRACKING =================
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        tracking_message = "Show your hand to the camera"

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            landmarks = hand.landmark

            tracking_message = "HAND DETECTED"

            def get_point(index):
                px = int(landmarks[index].x * WIDTH)
                py = int(landmarks[index].y * HEIGHT)

                px = max(0, min(WIDTH - 1, px))
                py = max(0, min(HEIGHT - 1, py))

                return px, py

            index_tip = get_point(8)
            index_joint = get_point(6)
            middle_tip = get_point(12)
            middle_joint = get_point(10)
            thumb_tip = get_point(4)

            raw_x, raw_y = index_tip

            # Smooth fingertip movement
            if smooth_x is None:
                smooth_x, smooth_y = raw_x, raw_y
            else:
                smooth_x += SMOOTHING * (raw_x - smooth_x)
                smooth_y += SMOOTHING * (raw_y - smooth_y)

            x = int(smooth_x)
            y = int(smooth_y)

            # Dynamic brush size
            distance = get_distance(
                raw_x, raw_y, thumb_tip[0], thumb_tip[1]
            )

            brush_size = int(
                np.interp(distance, [15, 150], [3, 12])
            )
            brush_size = max(3, min(brush_size, 12))

            cv2.circle(img, (x, y), 8, (0, 255, 255), -1)

            # ================= COLOR SELECTION =================
            if raw_y < 55 and raw_x < 400:
                finish_stroke()
                reset_tracking()

                if raw_x < 100:
                    color = (0, 0, 255)
                elif raw_x < 200:
                    color = (0, 255, 0)
                elif raw_x < 300:
                    color = (255, 0, 0)
                else:
                    color = (0, 0, 0)

            else:
                index_up = index_tip[1] < index_joint[1]
                middle_up = middle_tip[1] < middle_joint[1]

                # Raise index finger and fold middle finger to draw
                if index_up and not middle_up:
                    tracking_message = "DRAWING - move index finger"

                    if prev_x is not None:
                        gap = get_distance(prev_x, prev_y, x, y)

                        if gap <= 80:
                            segment = (
                                prev_x, prev_y, x, y,
                                color, brush_size
                            )
                            current_stroke.append(segment)

                            draw_smooth_line(
                                canvas, prev_x, prev_y, x, y,
                                color, brush_size
                            )
                        else:
                            finish_stroke()

                    prev_x, prev_y = x, y

                # Raise both index and middle fingers to stop drawing
                elif index_up and middle_up:
                    finish_stroke()
                    reset_tracking()
                    tracking_message = "DRAWING PAUSED"

                else:
                    finish_stroke()
                    reset_tracking()
                    tracking_message = "Raise index finger only to draw"

            mp_draw.draw_landmarks(
                img, hand, mp_hands.HAND_CONNECTIONS
            )

        else:
            finish_stroke()
            reset_tracking()

        # ================= DISPLAY =================
        output = cv2.add(img, canvas)

        status_color = (
            (0, 255, 0)
            if result.multi_hand_landmarks
            else (0, 165, 255)
        )

        cv2.putText(
            output, tracking_message, (10, 78),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            status_color, 2, cv2.LINE_AA
        )

        # Display the last recognized voice command on the webcam.
        cv2.putText(
            output, voice_message, (10, 110),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48,
            (0, 255, 255), 1, cv2.LINE_AA
        )

        cv2.putText(
            output,
            "U: Undo | C: Clear | S: Save | V: Voice | ESC: Exit",
            (8, HEIGHT - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43,
            (255, 255, 255), 1, cv2.LINE_AA
        )

        cv2.imshow("Air Drawing Advanced", output)
        key = cv2.waitKey(1) & 0xFF

        # ================= KEYBOARD CONTROLS =================
        if key == ord('v'):
            finish_stroke()
            reset_tracking()

            command = get_voice_command()

            if command:
                voice_message = "You said: " + command

                if "red" in command:
                    color = (0, 0, 255)
                    voice_message = "Red color selected"

                elif "green" in command:
                    color = (0, 255, 0)
                    voice_message = "Green color selected"

                elif "blue" in command:
                    color = (255, 0, 0)
                    voice_message = "Blue color selected"

                elif "erase" in command or "black" in command:
                    color = (0, 0, 0)
                    voice_message = "Eraser selected"

                elif "undo" in command:
                    if strokes:
                        strokes.pop()
                        redraw_canvas()
                    voice_message = "Undo command"

                elif "clear" in command:
                    clear_canvas()
                    voice_message = "Canvas cleared"

                else:
                    voice_message = "You said: " + command + " (no action)"

            else:
                voice_message = "No speech detected - try again"

        elif key == ord('u'):
            finish_stroke()

            if strokes:
                strokes.pop()
                redraw_canvas()

            reset_tracking()

        elif key == ord('c'):
            clear_canvas()
            voice_message = "Canvas cleared"

        elif key == ord('s'):
            finish_stroke()

            if cv2.imwrite("drawing.png", canvas):
                print("Drawing saved as drawing.png")
            else:
                print("Unable to save drawing.")

        elif key == 27:
            break

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
