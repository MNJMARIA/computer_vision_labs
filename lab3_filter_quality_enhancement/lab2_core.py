# Ядро ЛР №2: лише функції (завантаження, метрики, методи, векторизація), БЕЗ запуску розрахунків.
# Тому файл можна імпортувати: import lab2_core. Методи й результати ті самі, що в lab2.py зі звіту ЛР2.
# Що змінено порівняно з lab2.py: (1) прибрано запуск, рисунки й Random Forest; (2) rule_mask перевіряє тінь
# лише у прямокутнику навколо плями, а не на всьому знімку - результат той самий, але значно швидше;
# (3) перед кожним GrabCut задається однакове зерно генератора, тому результат не залежить від порядку викликів.
import itertools
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

ROI = (400, 0, 1600, 900)         # x1, y1, x2, y2: ділянка головного кампусу
S = 0.5                           # працюємо із зображенням вдвічі меншим: швидше
ETALON_COUNT = 39                 # скільки будівель у головному кампусі КПІ я порахувала вручну (еталонна кількість)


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


def shadow_share(cand, shadow, dx, dy, amin, pad=8):
    """
    Для кожної плями: яка частка пікселів у смузі, зсунутій на (dx, dy), темна (тінь). -1 = пляма замала або це фон.
    Рахуємо у прямокутнику навколо плями (+ запас pad), а не на всьому знімку, тому працює швидко.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    share = np.full(n, -1.0)
    move = np.float32([[1, 0, dx], [0, 1, dy]])
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < amin * H * W:
            continue
        x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W), min(y + h + pad, H)
        blob = labels[y0:y1, x0:x1] == i
        band = (cv2.warpAffine(blob.astype(np.uint8), move, (x1 - x0, y1 - y0)) > 0) & ~blob    # смуга з боку тіні
        if band.any():
            share[i] = shadow[y0:y1, x0:x1][band].mean()
    return n, labels, stats, share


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
    n, labels, stats, share = shadow_share(cand, shadow, dx, dy, p["amin"])
    good = share >= p["shadow_frac"]                                      # лишаємо плями, біля яких досить тіні
    out = good[labels]
    return split_touching(out, p["ws"]) if p["ws"] else out


def grabcut_best(img, found, top):
    """GrabCut для top найкращих за IoU масок (кількість плям 38-110). Однакові маски рахуються один раз, виклики йдуть паралельно."""
    best = sorted([f for f in found if 38 <= f[0]["count"] <= 110], key=lambda f: -f[0]["iou"])[:top]
    unique = {f[1].tobytes(): f[1] for f in best}

    def one(mask):
        cv2.setRNGSeed(0)                                       # однакове зерно - однаковий результат при кожному запуску
        return refine_grabcut(img, mask) & campus

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        done = dict(zip(unique, pool.map(one, unique.values())))
    return [(metrics(done[f[1].tobytes()]), done[f[1].tobytes()], dict(f[2], grabcut=1)) for f in best]


def search_rules(img):
    """Перебір параметрів правил (1152 комбінації + уточнення GrabCut). Повертає (всі комбінації, внесок кожного кроку правил)."""
    img = improve(img)
    _cache.clear()
    names = ("sat_pct", "green_pct", "v_pct", "local", "shadow_pct", "shadow_frac", "amin", "ws", "road_len")
    grid = itertools.product((30, 45, 60), (60, 75), (50, 65), (0, 10), (25, 35), (0.0, 0.2, 0.3),
                             (0.0003, 0.0006), (0, 0.5), (0, 90))
    found = []
    for values in grid:
        p = dict(zip(names, values))
        mask = rule_mask(img, p)
        mask = mask & campus                                    # рахуємо тільки територію кампусу
        found.append((metrics(mask), mask, p))
    steps = {"тільки колір і яскравість": pick([f for f in found if f[2]["road_len"] == 0 and f[2]["shadow_frac"] == 0 and f[2]["ws"] == 0]),
             "+ відсікання доріг": pick([f for f in found if f[2]["road_len"] > 0 and f[2]["shadow_frac"] == 0 and f[2]["ws"] == 0]),
             "+ правило тіні": pick([f for f in found if f[2]["road_len"] > 0 and f[2]["shadow_frac"] > 0 and f[2]["ws"] == 0]),
             "+ watershed": pick([f for f in found if f[2]["road_len"] > 0 and f[2]["shadow_frac"] > 0 and f[2]["ws"] > 0])}
    # 6) уточнення меж GrabCut: застосовуємо до 200 найперспективніших комбінацій (повний перебір був би надто довгим)
    refined = grabcut_best(img, found, 200)
    steps["+ GrabCut (уточнення меж)"] = pick(refined)
    found += refined
    return found, steps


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
