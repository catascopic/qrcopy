"""Scan QR codes from the webcam and append their contents to a text file.

Every new code is appended to the current file, so a file split across a
sequence of QR codes is rebuilt by scanning them in order. The file is created
on the first scan; press n to make the next scan start a new file. Press r to
undo the last appended code (repeatedly, back to the start of the file).

A preview window shows the camera feed, outlines any detected QR code in green,
and flashes a green border when a code is appended. Press s to save the current
camera frame to frames/ (useful for testing codes that won't read). Press q or
Esc (or close the window) to quit.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

WINDOW = "QR Scanner"
FLASH_FRAMES = 10
CAMERA_SIZE = (1920, 1080)  # requested; the camera falls back to the nearest size it supports
DISPLAY_WIDTH = 960  # preview is scaled down to this; decoding still uses the full frame
FRAMES_DIR = Path(__file__).parent / "frames"
MESSAGE_SECONDS = 2.0


def corners(result):
    p = result.position
    return np.array(
        [
            [p.top_left.x, p.top_left.y],
            [p.top_right.x, p.top_right.y],
            [p.bottom_right.x, p.bottom_right.y],
            [p.bottom_left.x, p.bottom_left.y],
        ],
        np.int32,
    )


def new_file(out_dir):
    path = out_dir / f"qr_{datetime.now():%Y-%m-%d_%H-%M-%S}.txt"
    # Two files started in the same second would otherwise share a name
    n = 2
    while path.exists():
        path = out_dir / f"qr_{datetime.now():%Y-%m-%d_%H-%M-%S}_{n}.txt"
        n += 1
    return path


def append(path, text):
    """Append text exactly as scanned and return the file size before it, for undoing."""
    # Binary mode, so \n isn't turned into \r\n and the returned offset is exact
    with path.open("ab") as f:
        start = f.tell()
        f.write(text.encode("utf-8"))
    return start


def truncate(path, size):
    with path.open("r+b") as f:
        f.truncate(size)


def draw_text(frame, text, y):
    # Black outline under white text so it stays readable on any background. The
    # outline is the same thin text drawn at small offsets: thicker strokes would
    # space the letters wider and drift out of line with the white text.
    for dx in (-2, -1, 0, 1, 2):
        for dy in (-2, -1, 0, 1, 2):
            cv2.putText(frame, text, (10 + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "scans",
                        help="folder to save scans into (default: scans/ next to this script)")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--no-mirror", action="store_true",
                        help="show the preview unmirrored")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)  # DSHOW opens faster on Windows
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")
    # Uncompressed video is often limited to a few frames per second at 1080p, so ask for MJPG
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
    print(f"Camera resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

    print(f"Saving scans to {args.out}")
    current = None  # file being appended to; None means the next scan starts a new one
    # (text, file size before it) for each code appended to the current file, in order.
    # Used to skip rescans and to undo with r.
    chunks = []
    flash = 0
    message, message_until = "", 0.0  # temporary third status line

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera stopped returning frames")
            break

        # Decode the full-size raw frame (a mirrored QR code won't read), then shrink
        # and mirror it for display
        results = zxingcpp.read_barcodes(frame, formats=zxingcpp.BarcodeFormat.QRCode)
        raw = frame
        scale = min(1.0, DISPLAY_WIDTH / frame.shape[1])
        if scale < 1.0:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if not args.no_mirror:
            frame = cv2.flip(frame, 1)

        for r in results:
            pts = (corners(r) * scale).astype(np.int32)
            if not args.no_mirror:
                pts[:, 0] = frame.shape[1] - 1 - pts[:, 0]
            cv2.polylines(frame, [pts], True, (0, 255, 0), 3)

            if any(text == r.text for text, _ in chunks):
                continue
            if current is None:
                current = new_file(args.out)
                print(f"Started {current.name}")
            chunks.append((r.text, append(current, r.text)))
            print(f"Appended code {len(chunks)} to {current.name}: {r.text[:60]!r}")
            flash = FLASH_FRAMES

        if flash:
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 255, 0), 12)
            flash -= 1
        if current is None:
            draw_text(frame, "Next scan starts a new file", 25)
        else:
            draw_text(frame, f"{current.name}: {len(chunks)} code{'s' if len(chunks) != 1 else ''}", 25)
        draw_text(frame, "n: new file   r: undo last code   s: save frame   q: quit", 50)
        if time.monotonic() < message_until:
            draw_text(frame, message, 75)
        cv2.imshow(WINDOW, frame)

        key = chr(cv2.waitKey(1) & 0xFF).lower()  # lower() so Caps Lock doesn't matter
        if key == "n" and current is not None:
            current = None
            chunks.clear()
            print("Next scan starts a new file")
        elif key == "r":
            if not chunks:
                message = "Nothing to undo"
            else:
                text, start = chunks.pop()
                if start == 0:
                    # Undid the only code: remove the now-empty file
                    current.unlink()
                    message = f"Undid code 1, removed {current.name}"
                    current = None
                else:
                    truncate(current, start)
                    message = f"Undid code {len(chunks) + 1}: {text[:30]!r}"
            print(message)
            message_until = time.monotonic() + MESSAGE_SECONDS
        elif key == "s":
            # Save the full-size, unmirrored frame without overlays, exactly as the decoder saw it
            FRAMES_DIR.mkdir(exist_ok=True)
            stamp = f"{datetime.now():%Y-%m-%d_%H-%M-%S-%f}"[:-3]  # milliseconds
            path = FRAMES_DIR / f"frame_{stamp}.png"
            cv2.imwrite(str(path), raw)
            print(f"Saved {path}")
            message, message_until = f"Saved {path.name}", time.monotonic() + MESSAGE_SECONDS
        elif key in ("q", "\x1b") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
