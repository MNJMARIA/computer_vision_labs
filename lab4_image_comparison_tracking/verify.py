# ЛР №4: перевірка на прикладах, де правильна відповідь відома заздалегідь. Запуск: python verify.py (до хвилини)
import contextlib
import io
import os

import cv2
import numpy as np

import compare_images as ci
import tracking
import trackers as tr

failed = []


def check(name, ok, info=""):
    print(f"  {'OK     ' if ok else 'ПОМИЛКА'} {name} {info}")
    if not ok:
        failed.append(name)


print("1. Порівняння знімків")
bing = ci.load("data/bing_kpi_raw.png")
prepare, box = ci.PREPARE["Гаусс + CLAHE"], (675, 540, 275, 120)
h, w = bing.shape[:2]
M = cv2.getRotationMatrix2D((w / 2, h / 2), 15, 0.8)                       # знімок навмисно повертаємо на 15° і зменшуємо до 0.8
turned = cv2.warpAffine(bing, M, (w, h))
r = ci.compare(bing, turned, box, prepare)
error = np.linalg.norm(ci.corners(box, r["M"]) - ci.corners(box, M), axis=1).max()
check("знімок проти своєї повернутої копії", r["P"] >= 0.95 and error < 2, f"- P = {r['P']:.2f}, похибка кутів рамки {error:.2f} пікс.")
scale, angle = np.hypot(r["M"][0, 0], r["M"][1, 0]), np.degrees(np.arctan2(r["M"][0, 1], r["M"][0, 0]))
check("знайдено правильні масштаб і кут", abs(scale - 0.8) < 0.01 and abs(angle - 15) < 0.3, f"- масштаб {scale:.3f}, кут {angle:.2f}°")
noise = np.random.default_rng(0).integers(0, 256, bing.shape, np.uint8)
r = ci.compare(bing, noise, box, prepare)
check("випадковий шум: об'єкт не знайдено", r["object"] < 4, f"- узгоджених точок {r['object']}")

# власна реалізація пошуку найближчих дескрипторів і тесту Лове за формулами проти cv2.BFMatcher
_, d1 = ci.find_points(prepare(bing)[540:660, 675:950], "SIFT")
_, d2 = ci.find_points(prepare(turned), "SIFT")
dist = np.sqrt(np.maximum((d1 ** 2).sum(1)[:, None] + (d2 ** 2).sum(1)[None] - 2 * d1 @ d2.T, 0))
near = np.argsort(dist, axis=1)[:, :2]
row = np.arange(len(d1))
mine = {(i, near[i, 0]) for i in row if dist[i, near[i, 0]] < 0.8 * dist[i, near[i, 1]]}
ready = {(m.queryIdx, m.trainIdx) for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.8 * n.distance}
check("тест Лове: власний розрахунок проти OpenCV", len(mine ^ ready) <= 1, f"- пар {len(mine)} і {len(ready)}")

print("2. Відстеження")
check("IoU однакових рамок, половини і без перетину", tr.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1 and
      abs(tr.iou((0, 0, 10, 10), (0, 0, 10, 5)) - 0.5) < 1e-9 and tr.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0)
# штучне відео: текстурований помаранчевий квадрат рухається по сірому фону відомою траєкторією
rng = np.random.default_rng(1)
back = cv2.GaussianBlur(rng.integers(90, 150, (240, 320, 1), np.uint8).repeat(3, 2), (5, 5), 0)
patch = cv2.GaussianBlur(np.uint8(np.array([20, 120, 220]) * rng.uniform(0.5, 1.1, (48, 48, 1)).clip(0, 1.1)), (3, 3), 0)
frames, truth = [], []
for t in range(80):
    x, y = 30 + 2 * t, int(90 + 40 * np.sin(t / 12))
    f = back.copy()
    f[y:y + 48, x:x + 48] = patch
    frames.append(f)
    truth.append((x, y, x + 48, y + 48))
for name, tracker in tr.make_trackers([back] * 30).items():
    r = tracking.run(tracker, frames, np.array(truth, float))
    check(f"відома траєкторія, {name}", r["iou"] > 0.6, f"- середній IoU {r['iou']:.2f}, похибка центра {r['error']:.1f} пікс.")

print("3. Режим камери (перевірка на відеофайлі, без вікна)")
with contextlib.redirect_stdout(io.StringIO()):
    count, boxes = tracking.live("data/cat.mp4", ["MeanShift", "Лукас-Канаде"], window=False, box=(378, 117, 665, 540), limit=40)
check("потік зчитано, відео записано", count == 40 and os.path.getsize("results/live.mp4") > 0)
check("рамка лишилась на об'єкті", all(tr.iou(b, tracking.read_boxes("cat", 0, 39)[39]) > 0.5 for b in boxes.values()))
os.remove("results/live.mp4")

print("\nУсі перевірки пройдено" if not failed else f"\nНе пройдено: {failed}")
