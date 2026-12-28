"""A live camera view with hand tracking. No photos, no recording, no audio, no widgets.

Run:    python Jarvis.py        (or "python Jarvis.py 1" for a second camera)
Needs:  Python 3.9 or newer, and:
        pip install mediapipe==0.10.21 "opencv-contrib-python<4.12" pillow

Tracking runs on this computer. Newer MediaPipe versions include usage logging to
Google with no off switch, so keep the version above.
"""
import sys
import threading
import tkinter as tk

import cv2
import mediapipe as mp
from PIL import Image, ImageTk

WINDOWS = sys.platform == "win32"


def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if WINDOWS else cv2.CAP_ANY)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    return cap


class HandTracker:
    """Finds up to two hands, as 21 (x, y) points each in 0..1 coordinates."""

    def __init__(self):
        self.model = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.6)

    def find(self, view):
        h, w = view.shape[:2]
        small = cv2.resize(view, (640, max(round(640 * h / w), 1)), interpolation=cv2.INTER_AREA)
        found = self.model.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        return [[(p.x, p.y) for p in hand.landmark]
                for hand in found.multi_hand_landmarks or []]


class Camera:
    """Reads and tracks frames in the background, reconnecting if the camera goes away."""

    def __init__(self, tracker, index=0, opener=open_camera):
        self.tracker, self.index, self.opener = tracker, index, opener
        self.latest = None  # only the newest (mirrored frame, hands), in memory
        self.error = False
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stopping.is_set():
            cap = self.opener(self.index)
            misses = 0
            while cap.isOpened() and misses < 20 and not self.stopping.is_set():
                ok, frame = cap.read()
                if ok:
                    frame = cv2.flip(frame, 1)  # mirrored, like a webcam view
                    self.latest = frame, self.tracker.find(frame)
                    self.error, misses = False, 0
                else:
                    misses += 1
                    self.stopping.wait(0.05)
            cap.release()
            self.latest, self.error = None, True
            self.stopping.wait(1)

    def stop(self):
        self.stopping.set()
        self.thread.join(timeout=2)


class App:
    def __init__(self, root, camera):
        self.root, self.camera = root, camera
        self.shown = self.picture = self.size = None
        scale = root.winfo_fpixels("1i") / 96

        root.title("Camera")
        root.geometry(f"{round(960 * scale)}x{round(540 * scale)}")
        root.minsize(round(320 * scale), round(180 * scale))
        self.canvas = tk.Canvas(root, bg="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.image = self.canvas.create_image(0, 0)
        self.text = self.canvas.create_text(
            0, 0, fill="white", font=("Segoe UI", 12), justify="center")

        root.protocol("WM_DELETE_WINDOW", self.close)
        self.update()

    def update(self):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if (w, h) != self.size:
            self.size, self.shown = (w, h), None  # redraw at the new size
            self.canvas.coords(self.image, w // 2, h // 2)
            self.canvas.coords(self.text, w // 2, h // 2)
            self.canvas.itemconfig(self.text, width=max(w - 40, 1))

        latest = self.camera.latest
        if latest is None:
            self.shown = None
            self.canvas.itemconfig(self.image, image="")
            self.canvas.itemconfig(self.text, text=(
                "Can’t reach the camera. Check that it’s connected, not in use by another "
                "app, and allowed in your camera privacy settings."
                if self.camera.error else "Starting camera…"))
        elif latest is not self.shown and w > 1:
            self.shown = latest
            frame, _ = latest  # hands are tracked but not drawn
            fh, fw = frame.shape[:2]
            ratio = min(w / fw, h / fh)
            size = max(int(fw * ratio), 1), max(int(fh * ratio), 1)
            view = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            view = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
            self.picture = ImageTk.PhotoImage(Image.fromarray(view), master=self.root)
            self.canvas.itemconfig(self.image, image=self.picture)
            self.canvas.itemconfig(self.text, text="")
        self.job = self.root.after(15, self.update)

    def close(self):
        self.root.after_cancel(self.job)
        self.camera.stop()
        self.root.destroy()


def main():
    index = 0
    if len(sys.argv) > 1:
        if not sys.argv[1].isdigit():
            sys.exit("Usage: python Jarvis.py [camera number]")
        index = int(sys.argv[1])
    if WINDOWS:  # stay sharp on high-resolution displays
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    App(root, Camera(HandTracker(), index))
    root.mainloop()


if __name__ == "__main__":
    main()
