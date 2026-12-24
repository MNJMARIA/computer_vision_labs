# ЛР №3: пошук будівель за "знімком ознак", який отримано після фільтрації та корекції кольору. Навчання на еталоні немає.
# Відмінність від правил ЛР2: там кожна ознака мала окремий жорсткий поріг (не пройшла одну - піксель відкинуто),
# тут ознаки спочатку складаються в одну оцінку, а поріг один. Слабка ознака не відкидає піксель, а лише знижує оцінку.
import itertools

import cv2
import numpy as np

import lab2_core as core

campus = core.campus
SHADOW_STEP = (5 * np.cos(np.radians(260)), 5 * np.sin(np.radians(260)))      # тінь падає вгору, як і в ЛР2
WEIGHTS = [(1, 0, 0, 0), (1, 1, 0, 0), (1, 0, 0, .5), (1, 1, 0, .5),          # ваги ознак: V, S, тон b*, тінь
           (1, 1, 1, 0), (1, 1, 1, .5), (0, 1, 1, 0), (.5, 1, 1, 0)]


def norm(x):
    """Нормування: від значення віднімаємо середнє по кампусу й ділимо на розкид, щоб ознаки мали однаковий масштаб."""
    x = x.astype(np.float32)
    return (x - x[campus].mean()) / (x[campus].std() + 1e-6)


def feature_maps(img):
    """Чотири ознаки даху. Більше значення = більше схоже на дах."""
    _, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    tone = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 2]                       # b*: мале - синюватий тон, велике - жовтий
    # тінь: чи є над пікселем (до 15 пікселів угору) помітна темна пляма
    dark = (val < np.percentile(val[campus], 25)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    up = np.zeros((31, 31), np.uint8)
    up[:16, 15] = 1                                                           # ядро дивиться лише вгору
    near_shadow = cv2.GaussianBlur(cv2.dilate(dark, up).astype(np.float32), (0, 0), 2)
    return {"V": norm(val), "S": norm(-sat.astype(np.float32)), "тон": norm(-tone.astype(np.float32)), "тінь": norm(near_shadow)}


def score_map(img, weights):
    """Знімок ознак: зважена сума чотирьох нормованих ознак."""
    return sum(w * f for w, f in zip(weights, feature_maps(img).values()))


def search(img, weights=WEIGHTS):
    """
    Перебір: ваги ознак (8) x поріг (4) x відсікання доріг (2) x частка тіні (3) x мінімальна площа (2) = 384 комбінації.
    У ЛР2 їх було 1152, тож кращий результат не є наслідком більшого перебору. Повертає [(метрики, маска, параметри)].
    """
    val = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
    shadow = val < np.percentile(val, 30)
    found = []
    for w, pct in itertools.product(weights, (68, 72, 76, 80)):
        score = score_map(img, w)
        cand = (score > np.percentile(score[campus], pct)).astype(np.uint8) * 255      # лишаємо пікселі з найбільшою оцінкою
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))       # прибираємо "крихти"
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))      # заповнюємо щілини
        for road_len in (0, 90):
            blobs = core.remove_roads(cand, road_len) if road_len else cand
            _, labels, stats, share = core.shadow_share(blobs, shadow, *SHADOW_STEP, 0.0003)
            for frac, amin in itertools.product((0, 0.2, 0.3), (0.0003, 0.0006)):
                good = (share >= frac) & (stats[:, 4] >= amin * core.H * core.W)
                mask = good[labels] & campus
                found.append((core.metrics(mask), mask,
                              dict(weights=w, pct=pct, road_len=road_len, shadow_frac=frac, amin=amin)))
    return found


def search_refined(img, weights=WEIGHTS, top=60):
    """Повний варіант: перебір + уточнення меж GrabCut для top найкращих масок."""
    found = search(img, weights)
    return found + core.grabcut_best(img, found, top)
