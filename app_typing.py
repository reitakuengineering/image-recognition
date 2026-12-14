"""Webcam hand-controlled virtual keyboard.

Point at a key with the index finger and pinch thumb to index finger to select
it. The composed text is shown in the preview; press C to copy it to clipboard.
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import mediapipe as mp
import pyperclip


CAM_INDEX = 0
WINDOW_NAME = "Hand Typing - pinch to select / C: copy / ESC: quit"
PINCH_DISTANCE = 0.055
KEYBOARD_ROWS = [
    list("QWERTYUIOP"),
    list("ASDFGHJKL"),
    list("ZXCVBNM") + ["⌫"],
    ["SPACE", "ENTER", "CLEAR", "COPY"],
]
KEY_GAP = 8
KEY_HEIGHT = 48
BOTTOM_MARGIN = 12


def draw_keyboard(frame, text: str, selected: Optional[str], message: str) -> None:
    height, width = frame.shape[:2]
    panel_top = max(0, height - 245)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, panel_top), (width, height), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    shown = text[-70:].replace("\n", "↵")
    cv2.putText(frame, f"Text: {shown}", (12, panel_top + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, message, (12, panel_top + 49),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 230, 255), 1, cv2.LINE_AA)

    rows_start = panel_top + 58
    for row_idx, row in enumerate(KEYBOARD_ROWS):
        row_width = width - 2 * KEY_GAP
        weights = [2.2 if key in ("SPACE", "ENTER", "CLEAR", "COPY") else
                   1.4 if key == "⌫" else 1 for key in row]
        available = row_width - KEY_GAP * (len(row) - 1)
        total_weight = sum(weights)
        x = KEY_GAP
        y = rows_start + row_idx * (KEY_HEIGHT + 5)
        for key, weight in zip(row, weights):
            key_width = int(available * weight / total_weight)
            active = key == selected
            color = (70, 145, 70) if active else (65, 65, 65)
            cv2.rectangle(frame, (x, y), (x + key_width, y + KEY_HEIGHT), color, -1)
            cv2.rectangle(frame, (x, y), (x + key_width, y + KEY_HEIGHT), (175, 175, 175), 1)
            label = "␣" if key == "SPACE" else key
            scale = 0.52 if len(label) > 1 else 0.72
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            cv2.putText(frame, label, (x + (key_width - tw) // 2,
                                       y + (KEY_HEIGHT + th) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
            x += key_width + KEY_GAP


def key_at(x: int, y: int, frame_width: int, frame_height: int) -> Optional[str]:
    panel_top = max(0, frame_height - 245)
    rows_start = panel_top + 58
    if y < rows_start:
        return None
    row_idx = (y - rows_start) // (KEY_HEIGHT + 5)
    if row_idx < 0 or row_idx >= len(KEYBOARD_ROWS):
        return None
    row = KEYBOARD_ROWS[row_idx]
    row_width = frame_width - 2 * KEY_GAP
    weights = [2.2 if key in ("SPACE", "ENTER", "CLEAR", "COPY") else
               1.4 if key == "⌫" else 1 for key in row]
    available = row_width - KEY_GAP * (len(row) - 1)
    total_weight = sum(weights)
    left = KEY_GAP
    for key, weight in zip(row, weights):
        key_width = int(available * weight / total_weight)
        if left <= x <= left + key_width and rows_start + row_idx * (KEY_HEIGHT + 5) <= y <= rows_start + row_idx * (KEY_HEIGHT + 5) + KEY_HEIGHT:
            return key
        left += key_width + KEY_GAP
    return None


def main() -> None:
    camera = cv2.VideoCapture(CAM_INDEX)
    if not camera.isOpened():
        print("カメラを開けません。CAM_INDEX の値を確認してください。")
        return

    text = ""
    message = "人差し指でキーを指し、親指とつまんで選択します。 C: コピー"
    was_pinching = False
    last_action = 0.0
    mp_hands = mp.solutions.hands
    drawer = mp.solutions.drawing_utils

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        ) as hands:
            while True:
                ok, frame = camera.read()
                if not ok:
                    message = "カメラ映像を取得できません。"
                    break
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)
                selected = None
                pinching = False

                if result.multi_hand_landmarks:
                    landmarks = result.multi_hand_landmarks[0]
                    drawer.draw_landmarks(frame, landmarks, mp_hands.HAND_CONNECTIONS)
                    index = landmarks.landmark[8]
                    thumb = landmarks.landmark[4]
                    px, py = int(index.x * width), int(index.y * height)
                    selected = key_at(px, py, width, height)
                    distance = ((index.x - thumb.x) ** 2 + (index.y - thumb.y) ** 2) ** 0.5
                    pinching = distance < PINCH_DISTANCE
                    color = (0, 255, 0) if pinching else (255, 190, 0)
                    cv2.circle(frame, (px, py), 11, color, -1)
                    if pinching:
                        cv2.line(frame, (px, py), (int(thumb.x * width), int(thumb.y * height)), color, 3)

                now = time.monotonic()
                if pinching and not was_pinching and now - last_action > 0.28 and selected:
                    if selected == "⌫":
                        text = text[:-1]
                    elif selected == "SPACE":
                        text += " "
                    elif selected == "ENTER":
                        text += "\n"
                    elif selected == "CLEAR":
                        text = ""
                    elif selected == "COPY":
                        try:
                            pyperclip.copy(text)
                            message = "テキストをクリップボードにコピーしました。貼り付けは Ctrl+V。"
                        except pyperclip.PyperclipException as exc:
                            message = f"コピーできませんでした: {exc}"
                    else:
                        text += selected
                    if selected != "COPY":
                        message = f"選択: {selected}"
                    last_action = now
                was_pinching = pinching

                draw_keyboard(frame, text, selected, message)
                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                if key in (ord("c"), ord("C")):
                    try:
                        pyperclip.copy(text)
                        message = "テキストをクリップボードにコピーしました。貼り付けは Ctrl+V。"
                    except pyperclip.PyperclipException as exc:
                        message = f"コピーできませんでした: {exc}"
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
