"""Show a file as an endless loop of fountain-coded QR codes for qrcopy.py to receive.

The first K frames are the file's blocks in order; every frame after that mixes
a random half of them. The receiver needs any K or so frames it catches, in any
order, so just point the camera at the screen until it says the file arrived.

Keys: f toggles fullscreen, + and - change speed, space pauses, q or Esc quits.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import segno

import fountain

WINDOW = "QR Sender"
QUIET_ZONE = 4  # modules of white border the QR spec asks for
STATUS_HEIGHT = 40
FPS_STEPS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]


def render(frame, ecc):
    qr = segno.make(frame, mode="byte", error=ecc, boost_error=False, micro=False)
    modules = np.array(qr.matrix, dtype=np.uint8)
    modules = np.pad(modules, QUIET_ZONE)
    return np.where(modules == 1, 0, 255).astype(np.uint8), qr.version


def compose(code, width, height, status):
    """Scale the code by a whole number of pixels per module, centered, with status below."""
    width, height = max(width, 200), max(height, 200)
    canvas = np.full((height, width), 255, np.uint8)
    room = min(width, height - STATUS_HEIGHT)
    scale = max(1, room // code.shape[0])
    big = cv2.resize(code, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    size = min(big.shape[0], room)
    big = big[:size, :size]
    top = max(0, (height - STATUS_HEIGHT - size) // 2)
    left = max(0, (width - size) // 2)
    canvas[top:top + size, left:left + size] = big
    cv2.putText(canvas, status, (10, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path, help="file to send")
    parser.add_argument("--block", type=int, default=600,
                        help="file bytes per QR code (default: 600); larger is faster "
                             "but needs a sharper camera image")
    parser.add_argument("--fps", type=int, default=6, help="QR codes per second (default: 6)")
    parser.add_argument("--ecc", choices="LMQH", default="M",
                        help="QR error correction level (default: M)")
    args = parser.parse_args()

    encoder = fountain.Encoder(args.file.name, args.file.read_bytes(), args.block)
    _, version = render(encoder.frame(0), args.ecc)
    fps_index = min(range(len(FPS_STEPS)), key=lambda i: abs(FPS_STEPS[i] - args.fps))
    print(f"Sending {args.file.name}: {encoder.length:,} bytes in {encoder.k} blocks "
          f"(QR version {version}, ECC {args.ecc}); one clean pass takes "
          f"{encoder.k / FPS_STEPS[fps_index]:.0f} s at {FPS_STEPS[fps_index]} fps")
    print("Keys: f fullscreen, + and - speed, space pause, q quit")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 900, 900 + STATUS_HEIGHT)
    fullscreen = False
    paused = False
    seq = 0
    code = None
    next_time = time.monotonic()

    while True:
        now = time.monotonic()
        if code is None or (not paused and now >= next_time):
            code, _ = render(encoder.frame(seq), args.ecc)
            shown = seq
            seq += 1
            next_time = max(next_time + 1 / FPS_STEPS[fps_index], now)

        _, _, width, height = cv2.getWindowImageRect(WINDOW)
        if shown < encoder.k:
            phase = f"block {shown + 1}/{encoder.k}"
        else:
            phase = f"mixed frame {shown - encoder.k + 1} (pass 1 had {encoder.k})"
        status = f"{phase}   {FPS_STEPS[fps_index]} fps{'   PAUSED' if paused else ''}"
        cv2.imshow(WINDOW, compose(code, width, height, status))

        wait = max(1, int((next_time - time.monotonic()) * 1000)) if not paused else 50
        key = chr(cv2.waitKey(wait) & 0xFF).lower()
        if key == "f":
            fullscreen = not fullscreen
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        elif key in ("+", "="):
            fps_index = min(fps_index + 1, len(FPS_STEPS) - 1)
        elif key in ("-", "_"):
            fps_index = max(fps_index - 1, 0)
        elif key == " ":
            paused = not paused
            next_time = time.monotonic()
        elif key in ("q", "\x1b") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
