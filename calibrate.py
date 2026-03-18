import sys
import cv2
import numpy as np

GRID_STEPS = [0.05 * i for i in range(1, 20)]


def launch_calibrator(image_path: str) -> None:
    img_orig = cv2.imread(image_path)
    if img_orig is None:
        print(f"ERROR: Cannot read '{image_path}'")
        sys.exit(1)

    # Scale down for display if too large
    max_display = 1200
    h, w = img_orig.shape[:2]
    scale = min(1.0, max_display / max(w, h))
    if scale < 1.0:
        img_orig = cv2.resize(img_orig, (int(w * scale), int(h * scale)))

    h, w = img_orig.shape[:2]
    overlay = img_orig.copy()
    drawing = False
    start_pt = (0, 0)
    show_grid = True
    history: list[tuple] = []

    def draw_grid(frame: np.ndarray) -> np.ndarray:
        out = frame.copy()
        for pct in GRID_STEPS:
            x = int(pct * w)
            y = int(pct * h)
            cv2.line(out, (x, 0), (x, h), (180, 180, 180), 1)
            cv2.line(out, (0, y), (w, y), (180, 180, 180), 1)
            cv2.putText(out, f"{pct:.0%}", (x + 2, 12),
                        cv2.FONT_HERSHEY_PLAIN, 0.8, (100, 100, 200), 1)
        return out

    def refresh(extra_rect=None):
        base = draw_grid(img_orig) if show_grid else img_orig.copy()
        # Draw history
        for (x1, y1, x2, y2) in history:
            cv2.rectangle(base, (x1, y1), (x2, y2), (0, 200, 80), 2)
        # Draw active drag
        if extra_rect:
            cv2.rectangle(base, extra_rect[0], extra_rect[1], (0, 120, 255), 2)
        cv2.imshow("Zone Calibrator  [g=grid  r=reset  q=quit]", base)

    def mouse_cb(event, x, y, flags, _):
        nonlocal drawing, start_pt, overlay

        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            start_pt = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            refresh(extra_rect=(start_pt, (x, y)))

        elif event == cv2.EVENT_LBUTTONUP and drawing:
            drawing = False
            px1 = min(start_pt[0], x) / w
            py1 = min(start_pt[1], y) / h
            px2 = max(start_pt[0], x) / w
            py2 = max(start_pt[1], y) / h

            # tambahan: hitung y_offset_pct sebagai selisih terhadap langkah grid sebelumnya
            lower_steps = [s for s in GRID_STEPS if s <= py1]
            lower = max(lower_steps) if lower_steps else 0.0
            y_offset_pct = py1 - lower

            print(f'\n"region": [{px1:.3f}, {py1:.3f}, {px2:.3f}, {py2:.3f}]')
            print(f'"x_range": [{px1:.3f}, {px2:.3f}]   '
                  f'"y_range": [{py1:.3f}, {py2:.3f}]')
            # cetak y_offset_pct persis seperti yang diminta
            print(f'"y_offset_pct": {y_offset_pct:.3f}   (offset from grid {lower:.3f})')

            history.append((
                int(px1 * w), int(py1 * h),
                int(px2 * w), int(py2 * h)
            ))
            refresh()

    cv2.namedWindow("Zone Calibrator  [g=grid  r=reset  q=quit]",
                    cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Zone Calibrator  [g=grid  r=reset  q=quit]", mouse_cb)

    print("=" * 60)
    print("  ZONE CALIBRATOR")
    print("  Drag rectangles → % coordinates print to console")
    print("  g = toggle grid    r = clear history    q = quit")
    print("=" * 60)

    refresh()

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("g"):
            show_grid = not show_grid
            refresh()
        elif key == ord("r"):
            history.clear()
            refresh()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "sample_form.jpg"
    launch_calibrator(path)