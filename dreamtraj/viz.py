"""Draw the predicted path on the input image."""
import numpy as np


def draw_path(image_bgr, pixels, max_width=1280):
    """pixels [13, 2] in native image coordinates.  The path runs from yellow (start) to red (end)."""
    import cv2
    im = image_bgr.copy()
    scale = min(1.0, max_width / im.shape[1])
    if scale < 1.0:
        im = cv2.resize(im, (int(im.shape[1] * scale), int(im.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    u, v = np.asarray(pixels)[:, 0] * scale, np.asarray(pixels)[:, 1] * scale
    t = np.linspace(0, len(u) - 1, 60)
    ui, vi = np.interp(t, np.arange(len(u)), u), np.interp(t, np.arange(len(v)), v)
    for j in range(1, len(ui)):
        f = j / (len(ui) - 1)
        cv2.line(im, (int(ui[j - 1]), int(vi[j - 1])), (int(ui[j]), int(vi[j])),
                 (int(60 + 20 * f), int(200 - 140 * f), int(255 * f)), 3, cv2.LINE_AA)
    for (x, y), color, r in (((ui[0], vi[0]), (0, 220, 255), 8), ((ui[-1], vi[-1]), (60, 60, 255), 7)):
        cv2.circle(im, (int(x), int(y)), r, color, -1)
        cv2.circle(im, (int(x), int(y)), r, (30, 30, 30), 1, cv2.LINE_AA)
    return im
