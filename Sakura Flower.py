import cv2, math
import numpy as np

SIZE = 2000
rng = np.random.default_rng(49)
SEGS, BLOOMS = [], []
PINK, DEEP, BARK = (224, 206, 255), (160, 118, 236), (30, 40, 66)

BG = np.zeros((SIZE, SIZE, 3), np.float32)
for y in range(SIZE):
    k = y / SIZE
    BG[y] = (62 + 26 * k, 32 + 22 * k, 24 + 60 * k)
for _ in range(22):
    p = tuple(int(v) for v in rng.integers(0, SIZE, 2))
    r = int(rng.integers(16, 52))
    cv2.circle(BG, p, r, (120, 78, 110), -1)
BG = cv2.GaussianBlur(BG, (0, 0), 12)

def grow(x, y, a, L, w, d):
    x2, y2 = x + L * math.cos(a), y - L * math.sin(a)
    SEGS.append((x, y, x2, y2, w, d))
    if d >= 4 and rng.random() < 0.8:
        BLOOMS.append((x2, y2, d, rng.uniform(0, 6.28)))
    if d == 7:
        return
    for s in (-1, 1):
        if d < 2 or rng.random() < 0.85:
            a2 = a + s * rng.uniform(0.25, 0.65)
            grow(x2, y2, a2, L * 0.78, w * 0.72, d +1)

grow(330, 1090, 1.3, 215, 30, 0)
N = len(BLOOMS)
FALL = rng.uniform(0, 1, (60, 3))

def petal(cx, cy, ang, r):
    s = np.linspace(-1, 1, 25)
    f = r * (0.5 + 0.5 * np.sqrt(1 - s * s))
    f = f - r * 0.16 * np.exp(-(s / 0.2) ** 2)
    q = s * r * 0.45
    x = cx + f * math.cos(ang) - q * math.sin(ang)
    y = cy + f * math.sin(ang) + q * math.cos(ang)
    return np.c_[np.r_[cx, x], np.r_[cy, y]]

def fill(img, pts, col):
    p = [(pts * 16).astype(np.int32)]
    cv2.fillPoly(img, p, col, cv2.LINE_AA, 4)

def bloom(img, x, y, ang, o):
    r = 48 * (0.2 + 0.8 * o)
    for k in range(5):
        a = ang + k * 2 * math.pi / 5
        fill(img, petal(x, y, a, r), PINK)
        fill(img, petal(x, y, a, r * 0.45), DEEP)
    for k in range (8):
        a = ang + k * 0.8 
        e = (int(x + r * 0.4 * math.cos(a))), int(y + r * 0.4 * math.sin(a))
        cv2.line(img, (int(x), int(y)), e, (120, 80, 215), 1)
        cv2.circle(img, e, 2, (70, 205, 245), -1, cv2.LINE_AA)

def render(t):
    fl = np.zeros((SIZE, SIZE, 3), np.uint8)
    for x, y, x2, y2, w, d in SEGS:
       g = min(max((t - d * 0.6) / 0.7, 0), 1)
       if g > 0:
           e = (int(x + (x2 - x) * g)), int(y + (y2 - y) * g)
           b = (int(x), int(y))
           cv2.line(fl, b, e, BARK, int(w) + 1, cv2.LINE_AA)
           cv2.circle(fl, e, int(w / 2) + 1, BARK, -1, cv2.LINE_AA)
    for x, y, d, a in BLOOMS:
        o = (t - 2.5 - d * 0.5 - a / 2.1 / 1.6)
        o = min(max(o, 0), 1)
        if o > 0:
            bloom(fl, x, y, a, 1 - (1 - o) ** 3)
    for i, (u, v, w) in enumerate(FALL):
        dt = t - 4 - v * 9 
        if dt > 0:
            x = u * SIZE + 40 * math.sin(dt * 1.7 + i)
            y = -30 + (70 + w * 90) * dt 
            fill(fl, petal(x, y, i + dt * 2.2, 24), PINK)
    mask = fl.max(2) > 0
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0 ), 9)
    shadow = np.roll(m, (14, 10), (0, 1))[..., None] * 0.5 
    img = BG * (1 - shadow)
    img[mask] = fl[mask]
    return img.astype(np.uint8)

if __name__ == '__main__':
    t = 0
    while t < 14:
        img = render(t)
        cv2.imshow("Sakura Flower", img)
        if cv2.waitKey(33) == 27:
            break
        t += 1 / 30
