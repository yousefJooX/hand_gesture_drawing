"""
Real-Time Hand Gesture Virtual Drawing & Effects
==================================================
Track a hand live with MediaPipe Hands, draw in the air with the index
finger, and control color / brush size / eraser / clear through an
on-screen, gesture-controlled toolbar. OpenCV handles the webcam feed,
the canvas, and all the drawing.

Gestures
--------
    Index finger only up     -> Draw mode (draws a stroke on the canvas)
    Index + middle up        -> Select mode (hover the header to pick a
                                 color, brush size, eraser, or Clear)
    Anything else            -> Idle (stroke resets, nothing is drawn)

Keyboard
--------
    q  quit
    s  save the current drawing as a PNG (white background)
    u  undo the last stroke / the last Clear

Run
---
    python hand_gesture_drawing.py
    python hand_gesture_drawing.py --camera 1   # if 0 isn't your webcam

Tested against: mediapipe==0.10.21, opencv-python, numpy<2
(newer mediapipe releases removed the classic `mp.solutions` API this
script uses -- see requirements.txt for why the version is pinned).
"""

import argparse
import os
import time
from collections import deque
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np

# --------------------------------------------------------------------------
# 1. Configuration
# --------------------------------------------------------------------------
CAM_WIDTH, CAM_HEIGHT = 1280, 720
WINDOW_NAME = "Air Canvas - Hand Gesture Drawing"
HEADER_HEIGHT = 100

MAX_HANDS = 2
DETECTION_CONFIDENCE = 0.7
TRACKING_CONFIDENCE = 0.6
MODEL_COMPLEXITY = 0          # 0 = lite (fast), 1 = full (slower, a bit more accurate)

SMOOTHING = 0.8               # weight on the raw new point each frame:
                               # 1 = no smoothing (instant, jittery) ... lower = smoother but more lag behind your real finger
UNDO_STACK_SIZE = 20
SAVE_DIR = "saved_drawings"

GLOW_DECAY = 0.85
GLOW_RADIUS = 18
GLOW_BLUR_KSIZE = 21
GLOW_WEIGHT = 0.55

FONT = cv2.FONT_HERSHEY_SIMPLEX

# BGR tuples -- OpenCV's channel order, not RGB
COLORS = {
    "Red": (0, 0, 255),
    "Green": (0, 200, 0),
    "Blue": (255, 120, 0),
    "Yellow": (0, 220, 220),
    "Purple": (200, 0, 160),
}
SIZES = {"Small": 6, "Medium": 14, "Large": 26}
ERASER_SIZES = {"Small": 25, "Medium": 50, "Large": 80}   # eraser stays chunkier than the brush at every tier

TIP_IDS = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky tips

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


# --------------------------------------------------------------------------
# 2. Gesture logic
# --------------------------------------------------------------------------
def fingers_up(landmarks):
    """[thumb, index, middle, ring, pinky] -> 1 if extended, else 0.

    Thumb is judged on x (it moves sideways). The other four are judged
    on y: tip above (numerically less than) the joint two spots below
    it means the finger is extended. Assumes the mirrored/selfie-view
    feed this app shows.
    """
    fingers = [1 if landmarks[TIP_IDS[0]].x < landmarks[TIP_IDS[0] - 1].x else 0]
    for tip_id in TIP_IDS[1:]:
        fingers.append(1 if landmarks[tip_id].y < landmarks[tip_id - 2].y else 0)
    return fingers


# --------------------------------------------------------------------------
# 3. Toolbar -- also doubles as the "gesture-controlled toolbar" bonus
# --------------------------------------------------------------------------
def build_toolbar():
    buttons = []
    y1, y2 = 10, HEADER_HEIGHT - 10
    x = 10

    for name, color in COLORS.items():
        buttons.append({"type": "color", "label": name, "color": color,
                         "x1": x, "y1": y1, "x2": x + 110, "y2": y2})
        x += 118

    buttons.append({"type": "eraser", "label": "Eraser", "color": None,
                     "x1": x, "y1": y1, "x2": x + 110, "y2": y2})
    x += 134

    for name, size in SIZES.items():
        buttons.append({"type": "size", "label": name, "value": size,
                         "x1": x, "y1": y1, "x2": x + 80, "y2": y2})
        x += 88

    x += 24
    buttons.append({"type": "clear", "label": "Clear", "color": None,
                     "x1": x, "y1": y1, "x2": x + 120, "y2": y2})
    return buttons


def get_button_at(x, y, buttons):
    for btn in buttons:
        if btn["x1"] <= x <= btn["x2"] and btn["y1"] <= y <= btn["y2"]:
            return btn
    return None


def draw_toolbar(frame, buttons, state):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], HEADER_HEIGHT), (40, 40, 40), -1, lineType=cv2.LINE_AA)

    for btn in buttons:
        x1, y1, x2, y2 = btn["x1"], btn["y1"], btn["x2"], btn["y2"]
        is_active = False

        if btn["type"] == "color":
            cv2.rectangle(frame, (x1, y1), (x2, y2), btn["color"], -1, lineType=cv2.LINE_AA)
            is_active = btn["label"] == state["color_name"] and not state["eraser_on"]
        elif btn["type"] == "eraser":
            cv2.rectangle(frame, (x1, y1), (x2, y2), (210, 210, 210), -1, lineType=cv2.LINE_AA)
            cv2.putText(frame, "Eraser", (x1 + 10, (y1 + y2) // 2 + 6), FONT, 0.55, (20, 20, 20), 2, cv2.LINE_AA)
            is_active = state["eraser_on"]
        elif btn["type"] == "size":
            cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 90), -1, lineType=cv2.LINE_AA)
            cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), btn["value"] // 2 + 2, (255, 255, 255), -1, lineType=cv2.LINE_AA)
            is_active = btn["label"] == state["size_name"]
        elif btn["type"] == "clear":
            cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 60, 210), -1, lineType=cv2.LINE_AA)
            cv2.putText(frame, "Clear", (x1 + 18, (y1 + y2) // 2 + 6), FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        if is_active:
            cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (255, 255, 255), 3, lineType=cv2.LINE_AA)

    return frame


def apply_selection(btn, state, canvas):
    if btn["type"] == "color":
        state["color_name"], state["color"] = btn["label"], btn["color"]
        state["eraser_on"] = False
    elif btn["type"] == "eraser":
        state["eraser_on"] = True
    elif btn["type"] == "size":
        state["size_name"], state["thickness"] = btn["label"], btn["value"]
        state["eraser_thickness"] = ERASER_SIZES[btn["label"]]
    elif btn["type"] == "clear":
        state["undo_stack"].append(canvas.copy())
        canvas[:] = 0


# --------------------------------------------------------------------------
# 4. Canvas compositing + the finger-trail glow effect
# --------------------------------------------------------------------------
def overlay_canvas(frame, canvas):
    """Punch a hole where the canvas has ink, then drop the canvas in --
    the standard trick for making strokes look opaque over live video."""
    canvas_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv_mask = cv2.threshold(canvas_gray, 20, 255, cv2.THRESH_BINARY_INV)
    inv_mask_bgr = cv2.cvtColor(inv_mask, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inv_mask_bgr)
    frame = cv2.bitwise_or(frame, canvas)
    return frame


def decay_glow(glow_layer):
    return (glow_layer.astype(np.float32) * GLOW_DECAY).astype(np.uint8)


def apply_glow(frame, glow_layer):
    blurred = cv2.GaussianBlur(glow_layer, (GLOW_BLUR_KSIZE, GLOW_BLUR_KSIZE), 0)
    return cv2.addWeighted(frame, 1.0, blurred, GLOW_WEIGHT, 0)


def save_canvas(canvas):
    os.makedirs(SAVE_DIR, exist_ok=True)
    white_bg = np.full_like(canvas, 255)
    mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) > 15
    white_bg[mask] = canvas[mask]
    filename = os.path.join(SAVE_DIR, f"drawing_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
    cv2.imwrite(filename, white_bg)
    print(f"Saved -> {filename}")
    return filename


# --------------------------------------------------------------------------
# 5. Per-hand gesture handling (called once per detected hand, per frame)
# --------------------------------------------------------------------------
def handle_hand(hand_landmarks, idx, frame, canvas, glow_layer, buttons, state):
    mp_drawing.draw_landmarks(
        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
        mp_styles.get_default_hand_landmarks_style(),
        mp_styles.get_default_hand_connections_style(),
    )

    lm = hand_landmarks.landmark
    x_idx, y_idx = int(lm[8].x * CAM_WIDTH), int(lm[8].y * CAM_HEIGHT)
    fingers = fingers_up(lm)

    glow_color = (60, 60, 60) if state["eraser_on"] else state["color"]
    cv2.circle(glow_layer, (x_idx, y_idx), GLOW_RADIUS, glow_color, -1)

    # Ring + pinky down disambiguates both gestures from an open palm or a
    # fist; thumb is ignored on purpose -- it's the least reliable of the
    # five landmarks to classify as up/down, and neither gesture needs it.
    others_down = fingers[3] == 0 and fingers[4] == 0
    selecting = fingers[1] == 1 and fingers[2] == 1 and others_down
    pointing = fingers[1] == 1 and fingers[2] == 0 and others_down

    if selecting:
        state["was_drawing"][idx] = False
        state["prev_point"][idx] = None
        cv2.circle(frame, (x_idx, y_idx), 14, (255, 255, 255), 2)
        if y_idx < HEADER_HEIGHT:
            btn = get_button_at(x_idx, y_idx, buttons)
            if btn:
                apply_selection(btn, state, canvas)
        return "Select"

    elif pointing and y_idx >= HEADER_HEIGHT:
        if not state["was_drawing"].get(idx, False):
            state["undo_stack"].append(canvas.copy())
            state["prev_point"][idx] = (x_idx, y_idx)
            state["was_drawing"][idx] = True

        px, py = state["prev_point"][idx]
        sx = int(SMOOTHING * x_idx + (1 - SMOOTHING) * px)
        sy = int(SMOOTHING * y_idx + (1 - SMOOTHING) * py)

        draw_color = (0, 0, 0) if state["eraser_on"] else state["color"]
        thickness = state["eraser_thickness"] if state["eraser_on"] else state["thickness"]
        cv2.line(canvas, (px, py), (sx, sy), draw_color, thickness, cv2.LINE_AA)
        state["prev_point"][idx] = (sx, sy)
        return "Drawing"

    else:
        state["was_drawing"][idx] = False
        state["prev_point"][idx] = None
        return "Idle"


# --------------------------------------------------------------------------
# 6. Main loop
# --------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Real-time hand gesture virtual drawing")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    return parser.parse_args()


def main():
    args = parse_args()

    cap = cv2.VideoCapture(args.camera)
    # MJPEG + a 1-frame buffer: most USB webcams stream compressed MJPG far
    # faster than raw/uncompressed at 720p, and a deep internal buffer is
    # what makes a feed visibly lag behind your real hand -- both set
    # *before* requesting the resolution, matching how most backends expect it.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    if not cap.isOpened():
        print(f"Could not open webcam index {args.camera}. Try --camera 1, --camera 2, etc.")
        return

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_HANDS,
        model_complexity=MODEL_COMPLEXITY,
        min_detection_confidence=DETECTION_CONFIDENCE,
        min_tracking_confidence=TRACKING_CONFIDENCE,
    )

    canvas = np.zeros((CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8)
    glow_layer = np.zeros((CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8)
    buttons = build_toolbar()

    state = {
        "color_name": "Red", "color": COLORS["Red"],
        "size_name": "Medium", "thickness": SIZES["Medium"],
        "eraser_thickness": ERASER_SIZES["Medium"],
        "eraser_on": False,
        "undo_stack": deque(maxlen=UNDO_STACK_SIZE),
        "prev_point": {}, "was_drawing": {},
    }

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    ptime = 0.0
    fps_smooth = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame not received; stopping.")
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            glow_layer = decay_glow(glow_layer)

            mode_label = "No hand"
            if results.multi_hand_landmarks:
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    mode_label = handle_hand(hand_landmarks, idx, frame, canvas, glow_layer, buttons, state)
            else:
                state["was_drawing"].clear()
                state["prev_point"].clear()

            frame = overlay_canvas(frame, canvas)
            frame = apply_glow(frame, glow_layer)
            frame = draw_toolbar(frame, buttons, state)

            ctime = time.time()
            dt = ctime - ptime
            ptime = ctime
            if dt > 0:
                fps_smooth = fps_smooth * 0.9 + (1.0 / dt) * 0.1 if fps_smooth else 1.0 / dt
            cv2.putText(frame, f"FPS: {int(fps_smooth)}   Mode: {mode_label}",
                        (10, CAM_HEIGHT - 50), FONT, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, "Index=Draw  Index+Middle=Select  q=Quit  s=Save  u=Undo",
                        (10, CAM_HEIGHT - 15), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                save_canvas(canvas)
            elif key == ord('u') and state["undo_stack"]:
                canvas = state["undo_stack"].pop()

    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands.close()


if __name__ == "__main__":
    main()
