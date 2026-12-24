# ЛР №3: перевірка фільтрів і корекцій. Запуск: python verify.py (до хвилини)
# 1) власна "сира" реалізація формул на NumPy порівнюється з OpenCV; 2) дослід зі штучним шумом (PSNR);
# 3) перевірка масок зон, метрик і точності суміщення еталона зі знімками.
import cv2
import numpy as np
from PIL import Image, ImageEnhance

import enhance as en
import lab2_core as core

gray = cv2.cvtColor(core.google, cv2.COLOR_BGR2GRAY)
inner = (slice(3, -3), slice(3, -3))                  # край знімка не порівнюємо: там фільтри по-різному добудовують пікселі
failed = []


def check(name, ok, info=""):
    print(f"  {'OK     ' if ok else 'ПОМИЛКА'} {name} {info}")
    if not ok:
        failed.append(name)


# ---------- 1. Власні реалізації за формулами ----------
def windows(img, k):
    """Усі вікна k x k: масив (рядки, стовпці, k, k)."""
    return np.lib.stride_tricks.sliding_window_view(np.pad(img, k // 2, mode="reflect"), (k, k))


def my_convolution(img, kernel):
    """Згортка: сума добутків пікселів вікна на ваги ядра (ядро симетричне, тому перевертати його не треба)."""
    return (windows(img, kernel.shape[0]) * kernel).sum(axis=(2, 3))


def my_gauss_kernel(k, sigma):
    x = np.arange(k) - k // 2
    g = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return np.outer(g, g) / np.outer(g, g).sum()


def my_bilateral(img, d, s_color, s_space):
    """Двосторонній фільтр: вага сусіда = Гаусс від відстані * Гаусс від різниці яскравостей."""
    w = windows(img.astype(np.float64), d)
    y, x = np.mgrid[:d, :d] - d // 2
    space = np.exp(-(x ** 2 + y ** 2) / (2 * s_space ** 2)) * (x ** 2 + y ** 2 <= (d // 2) ** 2)     # OpenCV бере круглий окіл
    weight = space * np.exp(-((w - img[..., None, None]) ** 2) / (2 * s_color ** 2))
    return (w * weight).sum(axis=(2, 3)) / weight.sum(axis=(2, 3))


def max_diff(a, b):
    return float(np.abs(a.astype(np.float64)[inner] - b.astype(np.float64)[inner]).max())


print("1. Власна реалізація проти OpenCV (найбільша різниця яскравості, шкала 0-255)")
small = gray[200:320, 200:360]
pairs = {
    "усереднення 5x5": (my_convolution(small, np.ones((5, 5)) / 25), cv2.blur(small, (5, 5))),
    "Гаусс 5x5, сигма 1.1": (my_convolution(small, my_gauss_kernel(5, 1.1)), cv2.GaussianBlur(small, (5, 5), 1.1)),
    "медіана 5x5": (np.median(windows(small, 5), axis=(2, 3)), cv2.medianBlur(small, 5)),
    "двосторонній d=9": (my_bilateral(small, 9, 30, 7), cv2.bilateralFilter(small, 9, 30, 7)),
    "вирівнювання гістограми (CDF)": (en.equalize_table(gray)[gray], cv2.equalizeHist(gray)),
}
for name, (mine, ready) in pairs.items():
    diff = max_diff(mine, ready)
    check(name, diff <= 1.01, f"- різниця {diff:.2f}")          # до 1 - це лише округлення до цілого

pil = Image.fromarray(cv2.cvtColor(core.google, cv2.COLOR_BGR2RGB))
sharp = cv2.cvtColor(np.array(ImageEnhance.Sharpness(pil).enhance(2)), cv2.COLOR_RGB2BGR)
lap = lambda im: cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
print(f"   Чіткість (дисперсія лапласіана): знімок {lap(core.google):.0f}, unsharp {lap(en.unsharp(core.google)):.0f}, "
      f"Pillow Sharpness(2) {lap(sharp):.0f}, після медіани {lap(en.median_filter(core.google)):.0f}")
check("unsharp і Pillow підвищують чіткість", min(lap(en.unsharp(core.google)), lap(sharp)) > lap(core.google))

# ---------- 2. Дослід зі штучним шумом ----------
print("2. Який фільтр найкраще прибирає шум: PSNR, дБ (більше - ближче до чистого знімка)")
rng = np.random.default_rng(0)
clean = core.google[30:]                              # без чорної смуги
normal = np.clip(clean + rng.normal(0, 15, clean.shape), 0, 255).astype(np.uint8)          # гауссів шум
impulse = clean.copy()                                # імпульсний шум "сіль і перець", 5 % пікселів
r = rng.random(clean.shape[:2])
impulse[r < 0.025], impulse[r > 0.975] = 0, 255
tests = {"без фільтра": lambda x: x, "усереднення 3x3": lambda x: en.mean_filter(x, 3), "Гаусс 3x3": lambda x: en.gauss_filter(x, 3),
         "медіана 3x3": lambda x: en.median_filter(x, 3), "двосторонній": lambda x: cv2.bilateralFilter(x, 9, 45, 2),
         "NLM": lambda x: en.nlm_filter(x, 10)}
psnr = {n: [cv2.PSNR(clean, f(x)) for x in (normal, impulse)] for n, f in tests.items()}
for n, (a, b) in psnr.items():
    print(f"   {n:<18} гауссів шум {a:5.1f} | імпульсний шум {b:5.1f}")
check("імпульсний шум найкраще прибирає медіана", max(psnr, key=lambda n: psnr[n][1]) == "медіана 3x3")

# ---------- 3. Маски, метрики, суміщення ----------
print("3. Маски зон, метрики, суміщення")
img = core.landsat
zone = en.zone_dark(img)
far = cv2.erode((~zone).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
out = en.in_zone(img, en.median_filter(img, 7), zone)
check("обробка в зоні не змінює пікселі далеко від зони", bool((out[far] == img[far]).all()), f"- перевірено {far.sum()} пікселів")
check("світла й темна зони не перетинаються", not (en.zone_bright(img) & zone).any())
m = core.metrics(core.etalon)
check("метрики: еталон проти себе", round(float(m["iou"]), 2) >= 0.99, f"- IoU {m['iou']:.3f}, плям {m['count']}")
check("метрики: порожня маска", core.metrics(np.zeros_like(core.etalon))["iou"] == 0)
for name, im in (("Landsat", core.landsat), ("Bing", core.bing), ("Google", core.google)):
    v = cv2.cvtColor(en.median_filter(im), cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    best = {}
    for dy in range(-6, 7):
        for dx in range(-6, 7):                       # зсуваємо еталон і дивимось, де будівлі найяскравіші відносно решти
            e = core.shift_mask(core.etalon, dx, dy)
            best[(dx, dy)] = v[e & core.campus].mean() - v[~e & core.campus].mean()
    dx, dy = max(best, key=best.get)
    check(f"еталон лежить на будівлях, {name}", np.hypot(dx, dy) <= 3, f"- найкращий зсув ({dx}, {dy}) пікс.")

print("\nУсі перевірки пройдено" if not failed else f"\nНе пройдено: {failed}")
