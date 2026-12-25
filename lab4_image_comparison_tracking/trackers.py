# ЛР №4, група вимог 2: шість класичних методів Object Tracking (без глибинного навчання).
# Усі мають однаковий вигляд: init(кадр, рамка) - запам'ятати об'єкт, update(кадр) - повернути нову рамку.
# Рамка всюди - це (x0, y0, x1, y1): лівий верхній і правий нижній кути.
import cv2
import numpy as np


def iou(a, b):
    """Перетин двох рамок, поділений на їх об'єднання: 1 - повний збіг, 0 - рамки не перетинаються."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / max(area(a) + area(b) - w * h, 1e-9)


def to_xywh(box, shape):
    """(x0, y0, x1, y1) -> (x, y, ширина, висота) цілими числами в межах кадру: такий формат потрібен OpenCV."""
    h, w = shape[:2]
    x0, y0 = int(np.clip(round(box[0]), 0, w - 5)), int(np.clip(round(box[1]), 0, h - 5))
    x1, y1 = int(np.clip(round(box[2]), x0 + 4, w)), int(np.clip(round(box[3]), y0 + 4, h))
    return x0, y0, x1 - x0, y1 - y0


def around(shape, box, scale):
    """Маска ділянки навколо рамки (рамка, збільшена в scale разів): за один кадр об'єкт не може зміститися далеко."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    w, h = (box[2] - box[0]) * scale / 2, (box[3] - box[1]) * scale / 2
    mask = np.zeros(shape[:2], np.uint8)
    mask[max(0, int(cy - h)):max(0, int(cy + h)), max(0, int(cx - w)):max(0, int(cx + w))] = 255
    return mask


class ColorTracker:
    """
    MeanShift і CamShift: шукають місце, де колір найбільше схожий на колір об'єкта.
    Колір описує гістограма H-S (тон і насиченість). Кольори, які є і в об'єкта, і поруч у фоні, отримують меншу вагу.
    adapt=False - MeanShift (розмір рамки сталий), adapt=True - CamShift (розмір рамки змінюється).
    """
    def __init__(self, adapt):
        self.adapt = adapt

    @staticmethod
    def histogram(hsv, mask):
        hist = cv2.calcHist([hsv], [0, 1], mask, [30, 16], [0, 180, 0, 256])
        return hist / max(hist.sum(), 1)

    def init(self, frame, box):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        inside = around(hsv.shape, box, 0.7)                                # центр рамки: там майже немає фону
        outside = cv2.bitwise_and(around(hsv.shape, box, 1.6), cv2.bitwise_not(around(hsv.shape, box, 1.0)))
        obj, back = self.histogram(hsv, inside), self.histogram(hsv, outside)
        ratio = np.float32(obj / (obj + back + 1e-6) * (obj > 1e-4))        # 1 - колір лише об'єкта, 0 - лише фону
        self.hist = cv2.normalize(ratio, None, 0, 255, cv2.NORM_MINMAX)
        self.box = tuple(box)

    def update(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        prob = cv2.calcBackProject([hsv], [0, 1], self.hist, [0, 180, 0, 256], 1)      # наскільки піксель схожий на об'єкт
        prob = cv2.bitwise_and(prob, around(hsv.shape, self.box, 1.4))
        stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 1)     # до 20 кроків або зсув менше 1 пікселя
        window = to_xywh(self.box, hsv.shape)
        if self.adapt:
            _, window = cv2.CamShift(prob, window, stop)
        else:
            _, window = cv2.meanShift(prob, window, stop)
        x, y, w, h = window
        if w > 4 and h > 4:
            self.box = (x, y, x + w, y + h)
        return self.box


class OpticalFlowTracker:
    """
    Оптичний потік Лукаса-Канаде: у рамці беруться кути (особливі точки), для кожної шукається нове місце в наступному кадрі.
    Зсув рамки - медіана зсувів точок, зміна розміру - медіана зміни відстаней між точками.
    """
    def points(self, gray):
        return cv2.goodFeaturesToTrack(gray, maxCorners=80, qualityLevel=0.01, minDistance=4, mask=around(gray.shape, self.box, 0.8))

    def init(self, frame, box):
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.box = np.array(box, float)

    def update(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        old = self.points(self.gray)
        if old is not None and len(old) >= 4:
            lk = dict(winSize=(15, 15), maxLevel=3)
            new, ok1, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, old, None, **lk)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, new, None, **lk)      # перевірка: точка має повернутися назад
            error = np.linalg.norm((back - old).reshape(-1, 2), axis=1)
            good = (ok1.ravel() == 1) & (ok2.ravel() == 1) & (error < 1)
            a, b = old.reshape(-1, 2)[good], new.reshape(-1, 2)[good]
            if len(a) >= 4:
                i, j = np.triu_indices(len(a), 1)                                          # усі пари точок
                dist_a, dist_b = np.linalg.norm(a[i] - a[j], axis=1), np.linalg.norm(b[i] - b[j], axis=1)
                far = dist_a > 5
                scale = np.median(dist_b[far] / dist_a[far]) if far.any() else 1.0
                center = (self.box[:2] + self.box[2:]) / 2 + np.median(b - a, axis=0)
                half = (self.box[2:] - self.box[:2]) / 2 * scale
                self.box = np.concatenate([center - half, center + half])
        self.gray = gray
        return tuple(self.box)


class BackgroundTracker:
    """Віднімання фону MOG2: фон вивчається по попередніх кадрах, рухомі пікселі біля старої рамки дають нову рамку."""
    RATE = 0.005                                                            # швидкість навчання 1/200: інакше об'єкт швидко "стає" фоном

    def __init__(self, warm_up=()):
        # пошук тіней вимкнено: сірий одяг MOG2 помилково вважає тінню і губить частину людини
        self.model = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)
        for frame in warm_up:                                               # кадри до появи об'єкта: вчимо фон
            self.model.apply(frame)

    def init(self, frame, box):
        self.model.apply(frame, learningRate=self.RATE)
        self.box = np.array(box, float)

    def update(self, frame):
        moving = self.model.apply(frame, learningRate=self.RATE)            # 255 - пікселі, що не схожі на фон
        moving = cv2.bitwise_and(moving, around(frame.shape, self.box, 1.2))
        moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        moving = cv2.morphologyEx(moving, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(moving, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            biggest = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(biggest)
            new = np.array([x, y, x + w, y + h], float)
            if iou(self.box, new) > 0.4:
                center, half = (self.box[:2] + self.box[2:]) / 2, (self.box[2:] - self.box[:2]) / 2
                center = 0.4 * center + 0.6 * (new[:2] + new[2:]) / 2       # центр рухаємо швидко, щоб не відстати від об'єкта,
                half = 0.9 * half + 0.1 * (new[2:] - new[:2]) / 2           # а розмір - повільно, щоб рамка не стрибала
                self.box = np.concatenate([center - half, center + half])
        return tuple(self.box)


class FilterTracker:
    """
    KCF і CSRT - готові трекери OpenCV на кореляційних фільтрах: фільтр налаштовується так, щоб давати пік на об'єкті,
    і довчається на кожному кадрі. Це класичні методи, нейромереж у них немає.
    """
    def __init__(self, name):
        module = cv2 if hasattr(cv2, f"Tracker{name}_create") else getattr(cv2, "legacy", None)
        if module is None:
            raise SystemExit("KCF і CSRT є лише в пакеті opencv-contrib-python. Виконай у терміналі:\n"
                             "  pip uninstall -y opencv-python\n  pip install opencv-contrib-python")
        self.tracker = getattr(module, f"Tracker{name}_create")()

    def init(self, frame, box):
        self.box = tuple(box)
        self.tracker.init(frame, to_xywh(box, frame.shape))

    def update(self, frame):
        ok, r = self.tracker.update(frame)
        if ok:
            self.box = (r[0], r[1], r[0] + r[2], r[1] + r[3])
        return self.box


def make_trackers(warm_up=()):
    """Нові (ще не ініціалізовані) трекери для одного запуску."""
    return {"MeanShift": ColorTracker(adapt=False), "CamShift": ColorTracker(adapt=True),
            "Лукас-Канаде": OpticalFlowTracker(), "MOG2": BackgroundTracker(warm_up),
            "KCF": FilterTracker("KCF"), "CSRT": FilterTracker("CSRT")}
