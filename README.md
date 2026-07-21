# Air Canvas — Real-Time Hand Gesture Virtual Drawing & Effects

Draw in the air with your index finger. MediaPipe Hands tracks the hand
live from the webcam, OpenCV renders the canvas and a gesture-controlled
toolbar on top of the video feed.

## Features

**Core**
- Live webcam capture (OpenCV) with hand landmarks + connections drawn on screen
- Index finger as a virtual pen; strokes persist on the canvas until cleared
- Smoothed strokes (exponential smoothing on the fingertip position) to cut jitter

**Extras**
- Color picker (5 colors) — gesture-selected from the on-screen header
- Brush size control (Small / Medium / Large)
- Eraser tool
- Clear canvas button
- Undo last stroke (`u`)
- Save drawing as a PNG with a white background (`s`)

**Bonus**
- Multi-hand support (draw with both hands at once)
- Gesture-controlled toolbar (no mouse/keyboard needed to pick a color or tool)
- Finger-trail glow effect that follows the fingertip and fades out

## Gestures

| Gesture | Meaning |
|---|---|
| ☝️ Index finger only | Draw |
| ✌️ Index + middle finger | Select — hover the header to pick a color, size, eraser, or Clear |
| Anything else (fist, open palm...) | Idle — stroke resets |

## Keyboard

| Key | Action |
|---|---|
| `q` | Quit |
| `s` | Save the drawing as a PNG (`saved_drawings/`) |
| `u` | Undo the last stroke (or the last Clear) |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> **Why `mediapipe==0.10.21` is pinned:** newer mediapipe releases
> (0.10.30+) removed the classic `mp.solutions.hands` API this script
> is built on. 0.10.21 is the newest version that still has it. See
> the comment in `requirements.txt`.

## Run

```bash
python hand_gesture_drawing.py
# or, if your webcam isn't index 0:
python hand_gesture_drawing.py --camera 1
```

## Tips

- Good, even lighting on your hand improves detection a lot.
- Keep your hand roughly 30–60cm from the camera.
- If detection feels jumpy, adjust `DETECTION_CONFIDENCE` /
  `TRACKING_CONFIDENCE` near the top of the script.
- `SMOOTHING` (0–1) trades responsiveness for smoothness.
