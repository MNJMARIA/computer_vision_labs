# ЛР №4, група вимог 1: порівняння того самого об'єкта на двох знімках за особливими точками.
# Landsat Explorer - "оперативний" знімок, Bing Maps - знімок високої якості, Google Maps - третій знімок для перевірки.
# Об'єкт: два корпуси КПІ з внутрішніми дворами. Знімки беремо сирі: масштаб у них різний, суміщення немає.
# Запуск: python compare_images.py (до 2 хв). Таблиці й рисунки - у папці results/.
import csv
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

import enhance as en

SHOW = True                                           # False - лише зберегти рисунки, вікна не відкривати
OUT = "results"
OBJECT = (555, 665, 400, 140)                         # об'єкт на знімку Landsat: x, y, ширина, висота
OTHER_OBJECTS = {"довгий корпус (північний захід)": (440, 185, 285, 145), "корпус з двором і крилом": (955, 660, 260, 170)}
RATIO = 0.8                                           # поріг тесту Лове
RANSAC_PX = 8                                         # допустима похибка, пікселів: дахи на знімках зсунуті на 5-8 через різний кут зйомки


def load(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return img


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def clahe(g, clip=3.0):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(g)


# ---------- 1. Підготовка знімків (фільтри й корекції з ЛР2 і ЛР3) ----------
PREPARE = {
    "без обробки": gray,
    "Гаусс": lambda im: cv2.GaussianBlur(gray(im), (0, 0), 1.2),
    "медіана 3x3": lambda im: gray(en.median_filter(im, 3)),
    "двосторонній": lambda im: gray(en.bilateral_filter(im)),
    "підвищення чіткості": lambda im: gray(en.unsharp(im)),
    "вирівнювання гістограми": lambda im: cv2.equalizeHist(gray(im)),
    "розтягування контрасту": lambda im: gray(en.stretch(im)),
    "CLAHE": lambda im: clahe(gray(im)),
    "медіана + CLAHE": lambda im: clahe(gray(en.median_filter(im, 3))),
    "двосторонній + CLAHE": lambda im: clahe(gray(en.bilateral_filter(im))),
    "Гаусс + CLAHE": lambda im: clahe(cv2.GaussianBlur(gray(im), (0, 0), 1.2)),
    "сильний Гаусс + CLAHE": lambda im: clahe(cv2.GaussianBlur(gray(im), (0, 0), 2)),
}


# ---------- 2. Особливі точки та їх порівняння ----------
def harris_points(g):
    """Кути Харріса як особливі точки (так само, як у прикладі викладача: поріг 0.01 від максимуму)."""
    strength = cv2.cornerHarris(np.float32(g), 2, 3, 0.04)
    peak = (strength == cv2.dilate(strength, np.ones((5, 5)))) & (strength > 0.01 * strength.max())       # лише вершини
    return [cv2.KeyPoint(float(x), float(y), 13) for y, x in np.argwhere(peak)]


def find_points(g, method):
    """Повертає (точки, дескриптори). Дескриптор - набір чисел, що описує околицю точки."""
    if method == "ORB":
        return cv2.ORB_create(10000).detectAndCompute(g, None)
    sift = cv2.SIFT_create(8000, contrastThreshold=0.02)
    points = harris_points(g) if method == "Харріс + SIFT" else sift.detect(g, None)
    points, des = sift.compute(g, points)
    return points, np.sqrt(des / (des.sum(axis=1, keepdims=True) + 1e-9))       # RootSIFT: корінь зменшує вплив яскравих меж


def in_box(points, box):
    x, y, w, h = box
    return np.array([x <= p.pt[0] <= x + w and y <= p.pt[1] <= y + h for p in points])


def compare(img1, img2, box, prepare, method="SIFT", ratio=RATIO, tolerance=RANSAC_PX):
    """
    Шукає об'єкт box зі знімка img1 на всьому знімку img2.
    1) тест Лове: пара придатна, якщо найкращий збіг помітно кращий за другий;
    2) RANSAC: лишає пари, які узгоджені з одним перетворенням "масштаб + поворот + зсув", тобто належать об'єкту.
    Ймовірність ідентифікації P = точки, що належать об'єкту / усі придатні точки, що беруть участь у порівнянні.
    """
    p1, d1 = find_points(prepare(img1), method)
    p2, d2 = find_points(prepare(img2), method)
    inside = in_box(p1, box)
    p1, d1 = [p for p, ok in zip(p1, inside) if ok], d1[inside]
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING if method == "ORB" else cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in pairs if m.distance < ratio * n.distance]
    a = np.float32([p1[m.queryIdx].pt for m in good]).reshape(-1, 2)
    b = np.float32([p2[m.trainIdx].pt for m in good]).reshape(-1, 2)
    M, ok = None, np.zeros(len(good), bool)
    if len(good) >= 3:
        cv2.setRNGSeed(0)                                                        # однаковий результат при кожному запуску
        M, mask = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=tolerance, maxIters=5000)
        ok = mask.ravel() > 0 if mask is not None else ok
    return dict(points=len(p1), good=len(good), object=int(ok.sum()), P=ok.sum() / max(len(good), 1), a=a, b=b, ok=ok, M=M)


def reference(img1, img2):
    """Еталонне перетворення між знімками: за точками ВСЬОГО знімка, а не об'єкта (як суміщення в ЛР2). Лише для перевірки."""
    h, w = img1.shape[:2]
    return compare(img1, img2, (0, 0, w, h), PREPARE["CLAHE"])["M"]


def correct(res, M, px=8):
    """Скільки точок, віднесених до об'єкта, справді лежать на ньому за еталонним перетворенням."""
    if not len(res["a"]):
        return 0
    error = np.linalg.norm(res["a"] @ M[:, :2].T + M[:, 2] - res["b"], axis=1)
    return int(((error < px) & res["ok"]).sum())


def corners(box, M):
    x, y, w, h = box
    return np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]) @ M[:, :2].T + M[:, 2]


# ---------- 3. Вивід ----------
def save_table(name, header, rows):
    with open(f"{OUT}/{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f, delimiter=";").writerows([header] + rows)


def line(name, res, M):
    row = [name, res["points"], res["good"], res["object"], correct(res, M), f"{res['P']:.2f}"]
    print(f"  {name:<44} точок {row[1]:>5} | придатних пар {row[2]:>4} | належать об'єкту {row[3]:>3} | з них вірно {row[4]:>3} | P = {row[5]}")
    return row


HEADER = ["варіант", "точок на об'єкті", "придатних пар", "належать об'єкту", "з них вірно", "P"]


def finish(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=120)
    if not SHOW:
        plt.close(fig)


def show(ax, img, title):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def draw_pairs(img1, img2, box, res, prepare):
    """Фрагмент Landsat ліворуч, Bing праворуч. Зелені лінії - точки об'єкта, червоні - хибні пари, жовте - знайдена рамка."""
    x, y, w, h = box
    pad = 60
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    left = prepare(img1)[y0:y + h + pad, x0:x + w + pad]
    left = cv2.cvtColor(cv2.resize(left, None, fx=1.6, fy=1.6), cv2.COLOR_GRAY2BGR)
    right = cv2.cvtColor(prepare(img2), cv2.COLOR_GRAY2BGR)
    H = max(left.shape[0], right.shape[0])
    canvas = np.full((H, left.shape[1] + right.shape[1] + 20, 3), 255, np.uint8)
    canvas[:left.shape[0], :left.shape[1]] = left
    canvas[:right.shape[0], left.shape[1] + 20:] = right
    shift = np.array([left.shape[1] + 20, 0])
    to_left = lambda p: tuple(np.int32((np.asarray(p) - (x0, y0)) * 1.6))
    cv2.rectangle(canvas, to_left((x, y)), to_left((x + w, y + h)), (0, 255, 255), 2)
    for a, b, ok in zip(res["a"], res["b"], res["ok"]):
        color = (0, 200, 0) if ok else (0, 0, 255)
        cv2.line(canvas, to_left(a), tuple(np.int32(b + shift)), color, 1, cv2.LINE_AA)
        cv2.circle(canvas, to_left(a), 3, color, -1)
        cv2.circle(canvas, tuple(np.int32(b + shift)), 3, color, -1)
    if res["M"] is not None and res["object"] >= 4:
        cv2.polylines(canvas, [np.int32(corners(box, res["M"]) + shift)], True, (0, 255, 255), 2)
    return canvas


def main():
    os.makedirs(OUT, exist_ok=True)
    landsat, bing, google = (load(f"data/{n}_kpi_raw.png") for n in ("landsat", "bing", "google"))
    M_bing, M_google = reference(landsat, bing), reference(landsat, google)
    print(f"Масштаб Bing відносно Landsat {np.hypot(*M_bing[0, :2]):.3f}, Google {np.hypot(*M_google[0, :2]):.3f}")

    print("\n=== 1. Обробка знімків (SIFT, тест Лове 0.8) ===")
    results = {n: compare(landsat, bing, OBJECT, f) for n, f in PREPARE.items()}
    save_table("table_prepare", HEADER, [line(n, r, M_bing) for n, r in results.items()])
    passed = [n for n, r in results.items() if r["P"] >= 0.9] or list(results)
    best = max(passed, key=lambda n: (results[n]["object"], results[n]["P"]))          # P >= 0.9 і найбільше точок об'єкта
    print(f"  Обрано: {best}")

    print(f"\n=== 2. Метод пошуку точок (обробка: {best}) ===")
    save_table("table_methods", HEADER, [line(f"{m}, {n}", compare(landsat, bing, OBJECT, PREPARE[n], m), M_bing)
                                         for m in ("SIFT", "Харріс + SIFT", "ORB") for n in ("без обробки", best)])

    print("\n=== 3. Поріг тесту Лове ===")
    rows, ratios = [], (0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
    for n in ("без обробки", best):
        rows += [line(f"{n}, поріг {r:.2f}", compare(landsat, bing, OBJECT, PREPARE[n], ratio=r), M_bing) for r in ratios]
    save_table("table_ratio", HEADER, rows)

    print("\n=== 4. Допустима похибка положення точки (RANSAC) ===")
    save_table("table_tolerance", HEADER, [line(f"{n}, похибка {t} пікс.", compare(landsat, bing, OBJECT, PREPARE[n], tolerance=t), M_bing)
                                           for n in ("без обробки", best) for t in (3, 5, 8, 12)])

    print("\n=== 5. Перевірка на інших даних (обробку вже обрано) ===")
    checks = [("Google, той самий об'єкт", google, OBJECT, M_google)]
    checks += [(f"{src}, {name}", img, box, M) for name, box in OTHER_OBJECTS.items()
               for src, img, M in (("Bing", bing, M_bing), ("Google", google, M_google))]
    rows = []
    for name, img, box, M in checks:
        for n in ("без обробки", best):
            rows.append(line(f"{name}: {n}", compare(landsat, img, box, PREPARE[n]), M))
    save_table("table_checks", HEADER, rows)

    print("\n=== 6. Контроль: об'єкта на знімку немає ===")
    empty = bing.copy()                                                          # закриваємо об'єкт сусіднім фрагментом знімка
    q = np.int32(corners(OBJECT, M_bing))
    (bx0, by0), (bx1, by1) = q.min(axis=0) - 15, q.max(axis=0) + 15
    empty[by0:by1, bx0:bx1] = bing[by0 - 210:by1 - 210, bx0 - 500:bx1 - 500]
    absent = compare(landsat, empty, OBJECT, PREPARE[best])
    save_table("table_control", HEADER, [line("об'єкт є", results[best], M_bing), line("об'єкт прибрано", absent, M_bing)])

    # ----- рисунки -----
    fig, axes = plt.subplots(1, 2, figsize=(16, 4), constrained_layout=True)
    for ax, img, M, title in zip(axes, (landsat, bing), (None, M_bing), ("Landsat Explorer: обраний об'єкт", "Bing Maps: той самий об'єкт")):
        pic = img.copy()
        x, y, w, h = OBJECT
        pts = np.int32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]) if M is None else np.int32(corners(OBJECT, M))
        cv2.polylines(pic, [pts], True, (0, 255, 255), 5)
        show(ax, pic, title)
    finish(fig, "fig_sources")

    x, y, w, h = OBJECT
    fig, axes = plt.subplots(2, 4, figsize=(16, 5.4), constrained_layout=True)
    for col, n in enumerate(("без обробки", "Гаусс", "CLAHE", best)):
        for row, (src, img, (cx0, cy0, cx1, cy1)) in enumerate((("Landsat", landsat, (x, y, x + w, y + h)), ("Bing", bing, (bx0, by0, bx1, by1)))):
            g = PREPARE[n](img)
            pts = [p for p in find_points(g, "SIFT")[0]]
            pic = cv2.drawKeypoints(g, pts, None, (0, 255, 0))[cy0:cy1, cx0:cx1]
            count = in_box(pts, (cx0, cy0, cx1 - cx0, cy1 - cy0)).sum()
            show(axes[row, col], pic, f"{src}, {n}: {count} точок")
    finish(fig, "fig_points")

    fig, axes = plt.subplots(2, 1, figsize=(15, 11), constrained_layout=True)
    for ax, n in zip(axes, ("без обробки", best)):
        r = results[n]
        show(ax, draw_pairs(landsat, bing, OBJECT, r, PREPARE[n]), f"{n}: придатних пар {r['good']}, належать об'єкту {r['object']}, P = {r['P']:.2f}")
    finish(fig, "fig_matches")

    fig, ax = plt.subplots(figsize=(15, 5.6), constrained_layout=True)
    show(ax, draw_pairs(landsat, empty, OBJECT, absent, PREPARE[best]), f"об'єкт прибрано: придатних пар {absent['good']}, узгоджених {absent['object']}, P = {absent['P']:.2f}")
    finish(fig, "fig_control")

    fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
    for n, color in (("без обробки", "tab:gray"), (best, "tab:green")):
        ax.plot(ratios, [compare(landsat, bing, OBJECT, PREPARE[n], ratio=r)["P"] for r in ratios], "o-", color=color, label=n)
    ax.axhline(0.9, color="tab:red", ls="--", label="вимога 0,9")
    ax.set(xlabel="поріг тесту Лове", ylabel="ймовірність ідентифікації P", ylim=(0, 1.05))
    ax.legend()
    ax.grid(alpha=0.3)
    finish(fig, "fig_ratio")
    print(f"\nГотово. Рисунки й таблиці: {OUT}/")
    if SHOW:
        plt.show()


if __name__ == "__main__":
    main()
