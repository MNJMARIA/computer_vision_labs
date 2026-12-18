# ЛР №2, група вимог 3: кількість будівель головного кампусу КПІ за знімками Landsat, Bing і Google Maps.
# Класичні методи комп'ютерного зору БЕЗ навчання на еталоні: 1) поріг + контури; 2) контури Canny/Roberts;
# 3) k-means; 4) правила (колір, яскравість, відсікання доріг, тінь, watershed, уточнення меж GrabCut). Результат векторизується (багатокутники, SVG, CSV). Еталон (розмальовка) потрібен лише для перевірки результату.
# Щоб не підганяти параметри під один знімок, додатково рахується "IoU на нових даних":
# параметри вибираються на одній половині знімка, а оцінюються на іншій.
# Додатково (RUN_RANDOM_FOREST = True) в кінці файлу є Random Forest - метод, що НАВЧАЄТЬСЯ на еталоні, лише для порівняння.
import itertools
import os
import textwrap

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROI = (400, 0, 1600, 900)         # x1, y1, x2, y2: ділянка головного кампусу
S = 0.5                           # працюємо із зображенням вдвічі меншим: швидше
ETALON_COUNT = 39                 # скільки будівель у головному кампусі КПІ я порахувала вручну (еталонна кількість)
RUN_RANDOM_FOREST = True          # True - додатково порахувати Random Forest (довго, потрібен scikit-learn)


# ---------- 1. Завантаження ----------
def load(path, interp=cv2.INTER_AREA):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    x1, y1, x2, y2 = ROI
    return cv2.resize(img[y1:y2, x1:x2], None, fx=S, fy=S, interpolation=interp)


landsat = load("data/landsat_kpi.png")
bing = load("data/bing_kpi.png")
google = load("data/google_kpi.png") if os.path.exists("data/google_kpi.png") else None   # Google Maps (необов'язково)
etalon = load("data/etalon_mask.png", cv2.INTER_NEAREST)[:, :, 0] > 0   # True = будівля (ручна розмальовка)
H, W = etalon.shape
# територія головного кампусу: сусідні будинки (за дорогою, житлові) не входять до завдання, тому поза нею результат не рахуємо
campus = load("data/campus_mask.png", cv2.INTER_NEAREST)[:, :, 0] > 0 if os.path.exists("data/campus_mask.png") else np.ones((H, W), bool)
print("кадр:", landsat.shape, "| еталон: будівель кампусу", ETALON_COUNT, "| частка будівель у кадрі", round(etalon.mean(), 3),
      "| територія кампусу", round(campus.mean(), 2), "кадру")


# ---------- 2. Метрики ----------
def n_objects(mask, min_area=40):
    """Кількість окремих білих плям (будівель) у масці."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return int((stats[1:, 4] >= min_area).sum())


def metrics(pred, min_area=40):
    pred = pred & campus                                        # лише територія кампусу
    tp = (pred & etalon).sum()                                  # пікселі, де збіглись і модель, і еталон
    precision = tp / max(pred.sum(), 1)                         # частка знайденого, що справді будівля
    recall = tp / etalon.sum()                                  # частка еталона, що знайдено
    n = n_objects(pred, min_area)
    return {"iou": tp / (pred | etalon).sum(),                  # перетин / об'єднання
            "f1": 2 * precision * recall / max(precision + recall, 1e-9),
            "precision": precision, "recall": recall,
            "count": n, "count_acc": 1 - abs(n - ETALON_COUNT) / ETALON_COUNT, "min_area": min_area}


def show_metrics(title, m, hold=None):
    extra = "" if hold is None else f" | IoU на нових даних {hold:.2f}"
    print(f"{title:<34} будівель {m['count']:>3} | точність кількості {m['count_acc']:.1%} | "
          f"IoU {m['iou']:.2f} | F1 {m['f1']:.2f} | precision {m['precision']:.2f} | recall {m['recall']:.2f}{extra}")


def detection_metrics(pred, thr=0.6, min_area=40):
    """
    Метрика за будівлями (за ідеєю: будівля знайдена правильно, якщо накладається на еталон приблизно на 60 %, і лише один раз).
    Кожна знайдена пляма і кожна будівля еталона мають не більше однієї пари. Пара правильна, якщо
    перетин / об'єднання (IoU) плями й будівлі еталона >= thr. Велика пляма, що накрила кілька будівель, дає лише одну пару.
    """
    pred = pred & campus
    n1, l1, s1, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    n2, l2, s2, _ = cv2.connectedComponentsWithStats(etalon.astype(np.uint8), connectivity=8)
    p_ok = {i for i in range(1, n1) if s1[i, 4] >= min_area}
    e_ok = {j for j in range(1, n2) if s2[j, 4] >= min_area}
    both = (l1 > 0) & (l2 > 0)
    keys, inter = np.unique(l1[both].astype(np.int64) * n2 + l2[both], return_counts=True)
    pairs = []
    for key, k in zip(keys, inter):
        i, j = divmod(int(key), n2)
        if i in p_ok and j in e_ok:
            iou = k / (s1[i, 4] + s2[j, 4] - k)
            if iou >= thr:
                pairs.append((iou, i, j))
    used_p, used_e, tp = set(), set(), 0
    for iou, i, j in sorted(pairs, reverse=True):               # найкращі пари першими, кожна пляма і будівля - один раз
        if i not in used_p and j not in used_e:
            used_p.add(i); used_e.add(j); tp += 1
    prec = tp / max(len(p_ok), 1)
    rec = tp / max(len(e_ok), 1)
    return {"tp": tp, "found": len(p_ok), "real": len(e_ok), "prec": prec, "rec": rec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-9)}


def show_objects(title, mask):
    for thr in (0.5, 0.6):
        d = detection_metrics(mask, thr)
        print(f"{title:<34} перекриття >= {thr:.0%}: вірно {d['tp']:>2} з {d['found']:>2} знайдених ({d['prec']:.0%}), "
              f"знайдено {d['tp']:>2} з {d['real']} будівель еталона ({d['rec']:.0%}) | F1 {d['f1']:.2f}")


def half_iou(mask, left):
    """IoU лише на лівій (left=True) або правій половині знімка."""
    sl = slice(0, W // 2) if left else slice(W // 2, W)
    a, b = mask[:, sl], etalon[:, sl]
    return (a & b).sum() / max((a | b).sum(), 1)


def pick(found):
    """Серед комбінацій з точністю кількості >= 95 % беремо ту, що має найбільший IoU (якщо таких нема - найближчу за кількістю)."""
    good = [f for f in found if f[0]["count_acc"] >= 0.95]
    return max(good, key=lambda f: f[0]["iou"]) if good else max(found, key=lambda f: (f[0]["count_acc"], f[0]["iou"]))


def holdout(found):
    """
    Чесна оцінка без підгонки: параметри обираємо за IoU на лівій половині, оцінюємо на правій, і навпаки.
    Повертає середній IoU на половині, яку параметри "не бачили".
    """
    left = [half_iou(f[1], True) for f in found]
    right = [half_iou(f[1], False) for f in found]
    on_right = right[int(np.argmax(left))]            # навчання зліва -> перевірка справа
    on_left = left[int(np.argmax(right))]             # навчання справа -> перевірка зліва
    return (on_left + on_right) / 2


# ---------- 3. Метод 1: поріг + контури ----------
def prepare(img, color, blur):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if color == "clahe":
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    elif color == "equalize":
        gray = cv2.equalizeHist(gray)
    elif color == "negative":
        gray = 255 - gray
    return cv2.GaussianBlur(gray, (blur, blur), 0)


def threshold_mask(img, p):
    gray = prepare(img, p["color"], p["blur"])
    if p["method"] == "otsu":
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, -6)
    k = np.ones((p["kernel"], p["kernel"]), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)            # прибирає дрібні білі "крихти"
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)           # заповнює чорні щілини
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(mask.shape, np.uint8)
    for c in cnts:                                              # лишаємо контури, схожі на будівлю
        area = cv2.contourArea(c)
        solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1)
        if p["amin"] * H * W <= area <= 0.05 * H * W and solidity >= p["solidity"]:
            cv2.drawContours(out, [c], -1, 255, -1)
    return out > 0


def search_threshold(img):
    """Перебір комбінацій (288). Повертає список (метрики, маска, параметри)."""
    found = []
    for color, blur, method, kernel, amin, sol in itertools.product(
            ["clahe", "equalize", "negative"], [3, 5], ["otsu", "adaptive"],
            [3, 5, 7], [0.0003, 0.0005, 0.001, 0.002], [0.5, 0.8]):
        p = dict(color=color, blur=blur, method=method, kernel=kernel, amin=amin, solidity=sol)
        mask = threshold_mask(img, p)
        mask = mask & campus                                    # рахуємо тільки територію кампусу
        found.append((metrics(mask), mask, p))
    return found


# ---------- 4. Метод 2: контури Canny / Roberts ----------
def roberts(gray):
    """Оператор Робертса: різниця діагональних сусідів, сила межі в кожній точці."""
    kx = np.array([[1, 0], [0, -1]], np.float32)
    ky = np.array([[0, 1], [-1, 0]], np.float32)
    gray = gray.astype(np.float32)
    return np.abs(cv2.filter2D(gray, -1, kx)) + np.abs(cv2.filter2D(gray, -1, ky))


def edge_mask(img, p):
    """Межі (Canny або Roberts) -> закриття щілин -> зовнішні контури -> заповнюємо ті, що схожі на будівлю."""
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(improve(img), cv2.COLOR_BGR2GRAY))
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if p["operator"] == "canny":
        edges = cv2.Canny(gray, p["low"], p["low"] * p["ratio"])
    else:
        r = roberts(gray)
        edges = (r > np.percentile(r, p["pct"])).astype(np.uint8) * 255
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((p["close"], p["close"]), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(edges.shape, np.uint8)
    for c in cnts:
        area = cv2.contourArea(c)
        solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1)
        if p["amin"] * H * W <= area <= 0.05 * H * W and solidity >= p["solidity"]:
            cv2.drawContours(out, [c], -1, 255, -1)
    return out > 0


def search_edges(img):
    """Перебір параметрів (108 комбінацій). Повертає список (метрики, маска, параметри)."""
    found = []
    for low, ratio, close, amin, sol in itertools.product((30, 50, 80), (2, 3), (3, 5, 7), (0.0003, 0.001), (0.5, 0.8)):
        p = dict(operator="canny", low=low, ratio=ratio, close=close, amin=amin, solidity=sol)
        mask = edge_mask(img, p)
        mask = mask & campus                                    # рахуємо тільки територію кампусу
        found.append((metrics(mask), mask, p))
    for pct, close, amin, sol in itertools.product((80, 88, 94), (3, 5, 7), (0.0003, 0.001), (0.5, 0.8)):
        p = dict(operator="roberts", pct=pct, close=close, amin=amin, solidity=sol)
        mask = edge_mask(img, p)
        mask = mask & campus                                    # рахуємо тільки територію кампусу
        found.append((metrics(mask), mask, p))
    return found


# ---------- 5. Метод 3: k-means (без навчання на еталоні) ----------
def kmeans_candidates(img):
    """
    Кластеризація пікселів за кольором і текстурою (cv2.kmeans). Еталон не використовується для навчання.
    Перебираються підмножини кластерів, які вважаємо будівлями. Повертає список (метрики, маска, параметри).
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    mean = cv2.blur(g, (9, 9))
    std = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - mean * mean, 0))              # текстура
    f = np.dstack([lab[..., 0], lab[..., 1], lab[..., 2], std, cv2.GaussianBlur(g, (0, 0), 2) - cv2.GaussianBlur(g, (0, 0), 15)])
    f = (f - f.mean((0, 1))) / (f.std((0, 1)) + 1e-6)                                # ознаки в одному масштабі
    data = f.reshape(-1, f.shape[2]).astype(np.float32)
    found = []
    for K in (4, 6, 8):
        cv2.setRNGSeed(0)
        _, labels, _ = cv2.kmeans(data, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                  3, cv2.KMEANS_PP_CENTERS)
        labels = labels.reshape(H, W)
        for r in range(1, K + 1):
            for subset in itertools.combinations(range(K), r):
                mask = np.isin(labels, subset).astype(np.uint8) * 255
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
                mask = mask & campus                                    # рахуємо тільки територію кампусу
                found.append((metrics(mask), mask, (K, subset)))
    return found


# ---------- 6. Метод 4: правила (колір + яскравість + тінь), без навчання ----------
def shift_mask(mask, dx, dy):
    """Зсуває маску на (dx, dy) пікселів."""
    return cv2.warpAffine(mask.astype(np.uint8), np.float32([[1, 0, dx], [0, 1, dy]]), (W, H)) > 0


def split_touching(mask, frac):
    """Watershed: розділяє будівлі, що зліпились в одну пляму, за картою відстаней."""
    m8 = mask.astype(np.uint8) * 255
    dist = cv2.distanceTransform(m8, cv2.DIST_L2, 5)                     # відстань до краю плями
    _, centers = cv2.threshold(dist, frac * dist.max(), 255, 0)          # "серцевини" будівель
    _, markers = cv2.connectedComponents(np.uint8(centers))
    markers = markers + 1
    markers[cv2.subtract(cv2.dilate(m8, np.ones((3, 3), np.uint8)), np.uint8(centers)) == 255] = 0   # 0 = невідомо
    markers = cv2.watershed(cv2.cvtColor(m8, cv2.COLOR_GRAY2BGR), markers)
    m8[markers == -1] = 0                                                # лінії поділу робимо чорними
    return m8 > 0


def improve(img):
    """Кращий знімок: bilateral-фільтр прибирає шум і зберігає межі, unsharp mask підсилює різкість країв."""
    smooth = cv2.bilateralFilter(img, 9, 30, 7)
    return cv2.addWeighted(smooth, 1.8, cv2.GaussianBlur(smooth, (0, 0), 2), -0.8, 0)


def remove_roads(cand, length):
    """
    Дороги - довгі прямі стрічки, будівлі коротші. Відкриття довгою лінією (у 9 напрямках) знаходить пікселі,
    що лежать на прямих відрізках довжиною >= length. Їх (трохи розширених) прибираємо з кандидатів.
    """
    roads = np.zeros(cand.shape, bool)
    for angle in range(0, 180, 20):
        kernel = np.zeros((length, length), np.uint8)
        c = length // 2
        dx, dy = np.cos(np.radians(angle)) * c, np.sin(np.radians(angle)) * c
        cv2.line(kernel, (int(c - dx), int(c - dy)), (int(c + dx), int(c + dy)), 1, 3)   # лінія завтовшки 3
        roads |= cv2.morphologyEx(cand, cv2.MORPH_OPEN, kernel) > 0
    roads = cv2.dilate(roads.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    out = cv2.morphologyEx(np.where(roads, 0, cand).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return out


def refine_grabcut(img, mask, shrink=3, grow=9, iters=5):
    """
    Уточнення меж (GrabCut, cv2.grabCut). Грубу маску правил вважаємо підказкою: її звужена частина - точно будівля,
    все далеко від неї - точно не будівля, а вузька смуга навколо межі - "невідомо". GrabCut сам ділить цю смугу за кольором
    (дах проти землі й дерев), тому межа лягає по краю даху. Навчання на еталоні не використовується.
    """
    m8 = mask.astype(np.uint8)
    sure_fg = cv2.erode(m8, np.ones((shrink, shrink), np.uint8))
    near = cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    gc = np.full(m8.shape, cv2.GC_BGD, np.uint8)
    gc[near > 0] = cv2.GC_PR_BGD
    gc[m8 > 0] = cv2.GC_PR_FGD
    gc[sure_fg > 0] = cv2.GC_FGD
    cv2.grabCut(img, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), iters, cv2.GC_INIT_WITH_MASK)
    return (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)


_cache = {}                                   # кандидати рахуємо один раз для однакових параметрів кольору


def rule_mask(img, p):
    """
    Знання про будівлі переписано правилами:
      1) дах світліший за дерева (вони майже чорні) і за околицю: яскравість вища за поріг і вища за розмитий фон;
      2) колір даху майже сірий (мала насиченість); пороги задано перцентилями. Дорога така ж світла, як дах, тому її
         відрізняють лише форма (довга смуга) і відсутність тіні. Перевірка: необов'язкове правило "не зелене"
         (індекс 2G - R - B) майже нічого не дає, бо дерева на знімках темні, а не зелені;
      3) будівля дає тінь: з боку, протилежного сонцю, поруч є темна смуга (дорога тіні не дає);
      4) (необов'язково) watershed розділяє будівлі, що злились в одну пляму;
      5) (необов'язково) довгі прямі стрічки (дороги, доріжки, залізниця) прибираються з кандидатів.
    """
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    b, g, r = [img[..., i].astype(np.float32) for i in range(3)]
    index = cv2.GaussianBlur(2 * g - r - b, (0, 0), 1)                    # "зелений індекс" (вклад малий: дерева на знімках темні, а не зелені)
    green = (index > np.percentile(index, p["green_pct"])) & (index > 5)   # 1) рослинність (поріг відносний: знімки різні)
    key = (id(img), p["green_pct"], p["v_pct"], p["local"], p["sat_pct"], p["road_len"])
    if key not in _cache:
        val_f = val.astype(np.float32)
        lighter = (val_f - cv2.GaussianBlur(val_f, (0, 0), 20)) > p["local"]  # 2) світліше за околицю
        bright = val > np.percentile(val, p["v_pct"])                        # 2) достатньо світлий
        cand = (bright & lighter & ~green & (sat <= np.percentile(sat, p["sat_pct"]))).astype(np.uint8) * 255
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        _cache[key] = remove_roads(cand, p["road_len"]) if p["road_len"] else cand      # 5) відсікання доріг
    cand = _cache[key]
    shadow = (val < np.percentile(val, p["shadow_pct"])) & ~green         # 3) темні пікселі
    dx, dy = 5 * np.cos(np.radians(260)), 5 * np.sin(np.radians(260))     # тінь падає вгору (напрям задано в коді)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    out = np.zeros((H, W), bool)
    for i in range(1, n):
        if stats[i, 4] < p["amin"] * H * W:
            continue
        blob = labels == i
        band = shift_mask(blob, dx, dy) & ~blob                           # смуга з боку тіні
        if band.sum() > 0 and shadow[band].mean() >= p["shadow_frac"]:
            out[blob] = True
    return split_touching(out, p["ws"]) if p["ws"] else out


def search_rules(img):
    """Перебір параметрів правил (1152 комбінації + уточнення GrabCut). Повертає (всі комбінації, внесок кожного кроку правил)."""
    img = improve(img)
    names = ("sat_pct", "green_pct", "v_pct", "local", "shadow_pct", "shadow_frac", "amin", "ws", "road_len")
    grid = itertools.product((30, 45, 60), (60, 75), (50, 65), (0, 10), (25, 35), (0.0, 0.2, 0.3),
                             (0.0003, 0.0006), (0, 0.5), (0, 90))
    found = []
    for k, values in enumerate(grid, 1):
        if k % 144 == 0:
            print(f"    правила: перебрано {k} з 1152 комбінацій...", flush=True)       # щоб було видно, що код працює
        p = dict(zip(names, values))
        mask = rule_mask(img, p)
        mask = mask & campus                                    # рахуємо тільки територію кампусу
        found.append((metrics(mask), mask, p))
    steps = {"тільки колір і яскравість": pick([f for f in found if f[2]["road_len"] == 0 and f[2]["shadow_frac"] == 0 and f[2]["ws"] == 0]),
             "+ відсікання доріг": pick([f for f in found if f[2]["road_len"] > 0 and f[2]["shadow_frac"] == 0 and f[2]["ws"] == 0]),
             "+ правило тіні": pick([f for f in found if f[2]["road_len"] > 0 and f[2]["shadow_frac"] > 0 and f[2]["ws"] == 0]),
             "+ watershed": pick([f for f in found if f[2]["road_len"] > 0 and f[2]["shadow_frac"] > 0 and f[2]["ws"] > 0])}
    # 6) уточнення меж GrabCut: застосовуємо до 200 найперспективніших комбінацій (повний перебір був би надто довгим)
    candidates = sorted([f for f in found if 38 <= f[0]["count"] <= 110], key=lambda f: -f[0]["iou"])[:200]
    print(f"    правила: уточнення меж GrabCut ({len(candidates)} комбінацій)...", flush=True)
    refined = []
    for _, mask0, p0 in candidates:
        mask = refine_grabcut(img, mask0) & campus
        refined.append((metrics(mask), mask, dict(p0, grabcut=1)))
    steps["+ GrabCut (уточнення меж)"] = pick(refined)
    found += refined
    return found, steps


# ---------- 7. Запуск ----------
sources = {"Landsat": landsat, "Bing": bing}
if google is not None:
    sources["Google"] = google
results = {}
for name, img in sources.items():
    found = search_threshold(img)
    m, mask, _ = pick(found)
    results[f"Поріг + контури, {name}"] = (m, mask)
    show_metrics(f"Поріг + контури, {name}", m, holdout(found))
    show_objects(f"Об'єкти, Поріг + контури, {name}", mask)

for name, img in sources.items():
    found = search_edges(img)
    m, mask, _ = pick(found)
    results[f"Контури Canny/Roberts, {name}"] = (m, mask)
    show_metrics(f"Контури Canny/Roberts, {name}", m, holdout(found))
    show_objects(f"Об'єкти, Контури Canny/Roberts, {name}", mask)

for name, img in sources.items():
    found = kmeans_candidates(img)
    m, mask, _ = pick(found)
    results[f"k-means, {name}"] = (m, mask)
    show_metrics(f"k-means (без навчання), {name}", m, holdout(found))
    show_objects(f"Об'єкти, k-means, {name}", mask)

rules_found = {}
for name, img in sources.items():
    print(f"Метод 4: правила, {name}...", flush=True)
    found, steps = search_rules(img)
    rules_found[name] = found
    m, mask, _ = pick(found)
    results[f"Правила, {name}"] = (m, mask)
    show_metrics(f"Правила (колір+тінь), {name}", m, holdout(found))
    show_objects(f"Об'єкти, Правила, {name}", mask)
    for step, (ms, _, _) in steps.items():                      # внесок кожного правила окремо
        print(f"{'':<34}   {step:<28} IoU {ms['iou']:.2f}, будівель {ms['count']}, точність кількості {ms['count_acc']:.1%}")


# ---------- 8. Векторизація: від растрової маски до багатокутників ----------
def vectorize(mask, eps=0.005, min_area=40, max_dev=1.5):
    """
    Растр -> вектор. Кожна біла пляма маски має контур (cv2.findContours). Контур замінюється багатокутником
    з меншою кількістю вершин (cv2.approxPolyDP): відхилення не більше eps * довжина контуру,
    але не більше max_dev пікселів (інакше величезні злиті плями перетворювались би на грубі зірки).
    """
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.approxPolyDP(c, min(eps * cv2.arcLength(c, True), max_dev), True) for c in cnts if cv2.contourArea(c) >= min_area]


def rasterize(polys):
    """Вектор -> растр: заливаємо багатокутники, щоб порівняти векторну версію з маскою."""
    out = np.zeros((H, W), np.uint8)
    for poly in polys:                                           # кожен багатокутник окремо (щоб не було ефекту "виключного АБО")
        cv2.fillPoly(out, [poly], 255)
    return out > 0


def save_vector(polys, name):
    """Зберігає векторний результат: SVG (малюнок із багатокутників) і CSV (таблиця будівель з координатами)."""
    os.makedirs("vector", exist_ok=True)
    k = 1 / S                                                    # координати повертаємо до розміру ділянки 1200x900
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(W * k)}" height="{int(H * k)}">',
           '<rect width="100%" height="100%" fill="white"/>']
    rows = ["id;площа_пікселів;вершин;центр_x;центр_y;координати_вершин"]
    for i, poly in enumerate(polys, 1):
        pts = poly.reshape(-1, 2) * k
        points = " ".join(f"{x:.0f},{y:.0f}" for x, y in pts)
        svg.append(f'<polygon id="b{i}" points="{points}" fill="#2ca02c" fill-opacity="0.5" stroke="#006400"/>')
        cx, cy = pts.mean(axis=0)
        rows.append(f"{i};{cv2.contourArea(poly) * k * k:.0f};{len(pts)};{cx:.0f};{cy:.0f};{points}")
    svg.append("</svg>")
    with open(f"vector/buildings_{name}.svg", "w", encoding="utf-8") as f:
        f.write("\n".join(svg))
    with open(f"vector/buildings_{name}.csv", "w", encoding="utf-8") as f:
        f.write("\n".join(rows))


print("\nВекторизація (багатокутники, approxPolyDP, відхилення не більше 0.5% довжини контуру і 1.5 пікселя):")
for name in sources:
    m, mask = results[f"Правила, {name}"]
    polys = vectorize(mask)
    vec = rasterize(polys)
    exact = rasterize(vectorize(mask, eps=0))                              # ті самі контури без спрощення
    iou_raster = (vec & exact).sum() / max((vec | exact).sum(), 1)         # чи втратили форму при спрощенні
    vertices = np.mean([len(p) for p in polys])
    print(f"  {name}: багатокутників {len(polys)}, у середньому {vertices:.1f} вершин | "
          f"IoU спрощених багатокутників з контурами до спрощення {iou_raster:.2f} | вектор проти еталона: IoU {metrics(vec)['iou']:.2f}")
    save_vector(polys, name)
print("  файли: vector/buildings_<знімок>.svg і vector/buildings_<знімок>.csv")

# ---------- Порівняння результатів трьох знімків (за методом правил) ----------
counts = {n: results[f"Правила, {n}"][0]["count"] for n in sources}
print("\nПорівняння знімків (правила). Кількість будівель:", ", ".join(f"{n} {c}" for n, c in counts.items()),
      f"| ручний еталон {ETALON_COUNT}")
names = list(sources)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        ma, mb = results[f"Правила, {a}"][1], results[f"Правила, {b}"][1]
        print(f"  збіг знайдених контурів {a} і {b}: IoU {(ma & mb).sum() / max((ma | mb).sum(), 1):.2f}")
# Еталон кількості = результат обробки Bing (як дозволяє завдання): шукаємо комбінацію для Landsat
bing_count = counts["Bing"]
near = [f for f in rules_found["Landsat"] if abs(f[0]["count"] - bing_count) / bing_count <= 0.05]
if near:
    best = max(near, key=lambda f: f[0]["iou"])
    print(f"  Еталон кількості = результат Bing ({bing_count}): Landsat знайшов {best[0]['count']} "
          f"(точність {1 - abs(best[0]['count'] - bing_count) / bing_count:.1%}), IoU з розфарбованим еталоном {best[0]['iou']:.2f}")
else:
    print(f"  Еталон кількості = результат Bing ({bing_count}): жодна комбінація для Landsat не дає кількість у межах 5 %")


# ---------- 9. Показ: прозора заливка + контури ----------
def draw_mask(base, mask, color, scale=3, alpha=0.25):
    """Напівпрозора заливка (25%) + тонкий контур: видно і саму будівлю, і її межу."""
    m = cv2.resize(mask.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) > 0
    fill = base.copy()
    fill[m] = color
    base[:] = cv2.addWeighted(base, 1 - alpha, fill, alpha, 0)          # змішуємо: 75% знімка + 25% кольору
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c * scale for c in cnts if cv2.contourArea(c) >= 40]
    cv2.drawContours(base, cnts, -1, color, 2)


def draw_poly(base, polys, color, scale=3, alpha=0.25):
    """Малює векторний результат: заливка багатокутників (25%) і їх контур."""
    big = [(p * scale).astype(np.int32) for p in polys]
    fill = base.copy()
    for poly in big:
        cv2.fillPoly(fill, [poly], color)
    base[:] = cv2.addWeighted(base, 1 - alpha, fill, alpha, 0)
    cv2.polylines(base, big, True, color, 2)


def enlarge(img):
    return cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)


backgrounds = {name: enlarge(img) for name, img in sources.items()}      # кожен метод малюємо на його знімку


def draw_panels(panels, rows, cols, file, show=True):
    """Малює панелі: еталон (червоний) і результат методу (зелений) на одному знімку. Підписи не накладаються."""
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.9 * rows), constrained_layout=True)
    for ax, (title, item) in zip(axes.ravel(), panels):
        out = backgrounds[title.split(", ")[-1]].copy()
        if not title.startswith("Вхідний"):
            draw_mask(out, etalon, (0, 0, 255))             # червоний = еталон (на "вхідному" знімку нічого не малюємо)
        if item is not None:
            m, mask = item
            draw_poly(out, vectorize(mask), (0, 255, 0))    # зелений = знайдено програмою (багатокутники)
            title += f"\nзнайдено {m['count']}, IoU {m['iou']:.2f}, F1 {m['f1']:.2f}"
        ax.imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")                                      # зайві порожні клітинки
    fig.suptitle("Вхідний знімок - чистий, без виділень (його бачать методи). Червоний - еталон, зелений - результат методу", fontsize=12)
    fig.savefig(file, dpi=100)
    if not show:
        plt.close(fig)                                      # тільки зберегти у файл, окреме вікно не відкривати


# 1-й рядок - вхідні знімки без виділень, 2-й - еталон, далі методи (рядки) на трьох знімках (стовпці)
panels = [(f"Вхідний знімок (без виділень), {name}", None) for name in sources]       # чисті знімки, які бачать методи
panels += [(f"Еталон, {name}", None) for name in sources]
for method in ("Поріг + контури", "Контури Canny/Roberts", "k-means", "Правила"):
    panels += [(k, v) for k, v in results.items() if k.startswith(method)]
draw_panels(panels, 6, len(sources), "result_compare.png", show=False)      # загальний рисунок для звіту (тільки файл)

# окреме велике вікно для кожного знімка: еталон + три методи, щоб було добре видно контури
for name in sources:
    own = [(f"Вхідний знімок (без виділень), {name}", None), (f"Еталон, {name}", None)]
    own += [(k, v) for k, v in results.items() if k.endswith(", " + name)]
    draw_panels(own, 2, 3, f"result_{name}.png")


# ---------- 10. Додатково: Random Forest (навчається на еталоні) ----------
# Перевірка чесна: навчання на лівій половині знімка - перевірка на правій, і навпаки.
# Але розмічений лише один знімок, тому модель частково запам'ятовує розмальовку (див. train_vs_test).
def features(img, with_color=False):
    """Ознаки кожного пікселя: яскравість, текстура, межі, відгук фільтра Габора (+ колір для Bing)."""
    g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    f = [g, cv2.GaussianBlur(g, (0, 0), 1.5), cv2.GaussianBlur(g, (0, 0), 5)]
    for k in (5, 11, 21, 41):                                   # середнє і розкид яскравості в околі
        mean = cv2.blur(g, (k, k))
        sq = cv2.blur(g * g, (k, k))
        f += [mean, np.sqrt(np.maximum(sq - mean * mean, 0))]
    f += [g - cv2.GaussianBlur(g, (0, 0), 15), g - cv2.GaussianBlur(g, (0, 0), 40)]   # світліше чи темніше за околицю
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))    # сила меж
    f += [cv2.GaussianBlur(mag, (0, 0), s) for s in (2, 5, 10)]
    for angle, wave in itertools.product((0, 45, 90, 135), (6, 12)):                   # фільтр Габора
        kernel = cv2.getGaborKernel((21, 21), 4.0, np.deg2rad(angle), wave, 0.5, 0, ktype=cv2.CV_32F)
        f.append(cv2.GaussianBlur(np.abs(cv2.filter2D(g, cv2.CV_32F, kernel)), (0, 0), 3))
    if with_color:
        f += list(cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)))
        b, gr, r = [img[..., i].astype(np.float32) for i in range(3)]
        f.append(2 * gr - r - b)                                # "зелений індекс": відрізняє рослинність
    return np.dstack(f)


def random_forest_probability(F):
    """
    Чесна перевірка: навчаємо на лівій половині знімка, передбачаємо праву, і навпаки.
    Модель ніколи не оцінюється на пікселях, на яких вчилась.
    """
    from sklearn.ensemble import RandomForestClassifier
    X = F.reshape(-1, F.shape[2])
    y = etalon.reshape(-1)
    cols = np.tile(np.arange(W), H)
    prob = np.zeros(H * W, np.float32)
    rng = np.random.RandomState(0)
    for train, test in ((cols < W // 2, cols >= W // 2), (cols >= W // 2, cols < W // 2)):
        idx = rng.choice(np.where(train)[0], 60000, replace=False)
        model = RandomForestClassifier(n_estimators=200, max_depth=18, min_samples_leaf=5,
                                       class_weight="balanced_subsample", n_jobs=-1, random_state=0)
        model.fit(X[idx], y[idx])
        prob[test] = model.predict_proba(X[test])[:, 1]         # ймовірність "будівля"
    return cv2.GaussianBlur(prob.reshape(H, W), (0, 0), 1.5)


def prob_to_mask(prob, thr):
    mask = ((prob > thr) * 255).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0


def calibrate(prob):
    """Підбираємо поріг ймовірності і мінімальну площу плями: кількість >= 95% від еталона і найбільший IoU."""
    candidates = []
    for thr in np.arange(0.15, 0.80, 0.025):
        mask = prob_to_mask(prob, thr)
        for min_area in (40, 80, 120, 160):
            candidates.append((metrics(to_polygons(mask, min_area), min_area), thr))   # багатокутники + метрики
    good = [c for c in candidates if c[0]["count_acc"] >= 0.95]
    # якщо 95% по кількості недосяжні - беремо найточнішу кількість
    return max(good, key=lambda c: c[0]["iou"]) if good else max(candidates, key=lambda c: (c[0]["count_acc"], c[0]["iou"]))


def train_vs_test(F, thr=0.4):
    """
    Перевірка "вчиться чи запам'ятовує": IoU на пікселях, на яких модель вчилась (train),
    і на пікселях, яких вона не бачила (test). Великий розрив означає перенавчання.
    """
    from sklearn.ensemble import RandomForestClassifier
    X = F.reshape(-1, F.shape[2])
    y = etalon.reshape(-1)
    cols = np.tile(np.arange(W), H)
    rng = np.random.RandomState(0)
    train_iou, test_iou = [], []
    for train, test in ((cols < W // 2, cols >= W // 2), (cols >= W // 2, cols < W // 2)):
        idx = rng.choice(np.where(train)[0], 60000, replace=False)
        model = RandomForestClassifier(n_estimators=200, max_depth=18, min_samples_leaf=5,
                                       class_weight="balanced_subsample", n_jobs=-1, random_state=0)
        model.fit(X[idx], y[idx])
        for part, store in ((train, train_iou), (test, test_iou)):
            pred = model.predict_proba(X[part])[:, 1] > thr
            store.append((pred & y[part]).sum() / max((pred | y[part]).sum(), 1))
    return np.mean(train_iou), np.mean(test_iou)


def to_polygons(mask, min_area, eps=0.005):
    """Векторизація: кожен контур замінюється багатокутником (cv2.approxPolyDP)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(mask.shape, np.uint8)
    for c in cnts:
        if cv2.contourArea(c) >= min_area:
            cv2.drawContours(out, [cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True)], -1, 255, -1)
    return out > 0


if RUN_RANDOM_FOREST:
    feats = {"Landsat": features(landsat), "Bing": features(bing, True)}
    if google is not None:
        feats["Google"] = features(google, True)
    variants = dict(feats)
    variants["Landsat + Bing"] = np.dstack([feats["Landsat"], feats["Bing"]])
    if google is not None:
        variants["Landsat + Bing + Google"] = np.dstack([feats["Landsat"], feats["Bing"], feats["Google"]])
    forest = {}
    for name, F in variants.items():
        prob = random_forest_probability(F)
        m, thr = calibrate(prob)
        forest[f"Random Forest, {name}"] = (m, to_polygons(prob_to_mask(prob, thr), m["min_area"]))
        show_metrics(f"Random Forest, {name}", m)
        show_objects(f"Об'єкти, Random Forest, {name}", to_polygons(prob_to_mask(prob, thr), m["min_area"]))
        tr, te = train_vs_test(F)
        print(f"{'':<34} IoU на навчальних пікселях {tr:.2f} | на нових (перевірка) {te:.2f}")
    backgrounds["Landsat + Bing"] = backgrounds["Landsat + Bing + Google"] = backgrounds["Landsat"]
    draw_panels([("Еталон, Landsat", None)] + list(forest.items()), (len(forest) + 3) // 3, 3, "result_forest.png")

plt.show()