# Розмітка еталонних рамок мишкою. Запуск: кнопка Run або python mark_boxes.py
# 1. У консолі введи номер об'єкта. 2. На кожному кадрі обведи об'єкт під жовтою стрілкою і натисни Enter.
# Backspace - попередній кадр. Esc - вийти до списку, не зберігаючи цей об'єкт (уже готові об'єкти лишаються).
# Рамки зберігаються в data/boxes_my.csv. Пункт 0 переносить їх у data/boxes.csv.
import csv
import os
import shutil

import cv2
import numpy as np

from trackers import iou
from tracking import SCENARIOS, read_frames

MAIN, MY = "data/boxes.csv", "data/boxes_my.csv"
# що обводити і через скільки кадрів зупинятися
HINTS = {
    "кіт": ("кіт разом із хвостом", 20),
    "позашляховик": ("маленька біла машина, що їде від пішохідного переходу", 14),
    "мікроавтобус": ("білий мікроавтобус ліворуч угорі, їде праворуч", 15),
    "БРДМ": ("корпус із колесами, без антен", 10),
    "вантажівка": ("уся видима частина вантажівки", 30),
    "чоловік": ("чоловік у світлій кепці й джинсах, від кепки до взуття", 15),
    "тролейбус": ("уся видима частина тролейбуса, навіть якщо попереду люди", 15),
}


def read(path):
    """Файл рамок -> словник: об'єкт -> рядки [номер кадру, x0, y0, x1, y1]."""
    boxes = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter=";"):
                boxes.setdefault(r["object"], []).append([int(r[c]) for c in ("frame", "x0", "y0", "x1", "y1")])
    return boxes


def write(path, boxes):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["object", "frame", "x0", "y0", "x1", "y1"])
        for obj, rows in boxes.items():
            writer.writerows([obj] + r for r in rows)


class Marker:
    """Вікно розмітки: запам'ятовує рамку, яку обводять мишкою."""
    def __init__(self):
        self.box = self.corner = None

    def mouse(self, event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.corner, self.box = (x, y), None
        elif self.corner and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            (a, b), (h, w) = self.corner, self.size
            x, y = min(max(x, 0), w), min(max(y, 0), h)
            box = [min(a, x), min(b, y), max(a, x), max(b, y)]
            self.box = box if box[2] - box[0] > 5 and box[3] - box[1] > 5 else None       # клацання - це не рамка
            if event == cv2.EVENT_LBUTTONUP:
                self.corner = None

    def ask(self, frame, hint, text):
        """Показує кадр, доки не натиснуто клавішу. Повертає код клавіші: 13 - Enter, 8 - Backspace, 27 - вихід."""
        self.size = frame.shape[:2]
        x, y = int((hint[0] + hint[2]) / 2), max(int(hint[1]) - 6, 16)
        while cv2.getWindowProperty("mark", cv2.WND_PROP_VISIBLE) >= 1:                   # вікно закрили хрестиком - вихід
            pic = frame.copy()
            cv2.fillPoly(pic, [np.array([(x, y), (x - 8, y - 14), (x + 8, y - 14)])], (0, 255, 255))
            if self.box:
                cv2.rectangle(pic, tuple(self.box[:2]), tuple(self.box[2:]), (0, 0, 255), 2)
            cv2.rectangle(pic, (0, 0), (430, 22), (0, 0, 0), -1)
            cv2.putText(pic, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.imshow("mark", pic)
            key = cv2.waitKey(20) & 0xFF
            if key in (8, 27) or key in (10, 13) and self.box:
                return 13 if key == 10 else key
        return 27


def mark(video, first, last, step, reference):
    """Зупиняється на потрібних кадрах і повертає обведені рамки. Порожній список - вийшли без збереження."""
    wanted = sorted(set(range(first, last + 1, step)) | {last})
    frames = read_frames(f"data/{video}", first, last)
    h, w = frames[0].shape[:2]
    cv2.namedWindow("mark", cv2.WINDOW_NORMAL)                 # вікно можна збільшити, якщо об'єкт малий
    cv2.resizeWindow("mark", int(w * min(1, 800 / h)), min(h, 800))
    marker, rows = Marker(), {}
    cv2.setMouseCallback("mark", marker.mouse)
    i = 0
    while i < len(wanted):
        number = wanted[i]
        hint = at(reference, number)
        marker.box = rows.get(number)
        key = marker.ask(frames[number - first], hint, f"{i + 1}/{len(wanted)}  Enter-next  Backspace-back  Esc-exit")
        if key == 27:
            rows = {}
            break
        if key == 8:
            i = max(i - 1, 0)
            continue
        rows[number] = marker.box
        print(f"  кадр {number} ({i + 1} з {len(wanted)}): {marker.box}", "" if iou(marker.box, hint) > 0.3 else "- схоже, це інший об'єкт. Backspace - повернутися")
        i += 1
    cv2.destroyAllWindows()
    return [[number] + list(rows[number]) for number in sorted(rows)]


def at(rows, i):
    """Рамка на кадрі i: між розміченими кадрами - лінійна інтерполяція."""
    t = np.array(rows, float)
    return [np.interp(i, t[:, 0], t[:, k]) for k in range(1, 5)]


def agreement(a, b):
    """Середній IoU двох розміток на всіх кадрах."""
    return np.mean([iou(at(a, i), at(b, i)) for i in range(b[0][0], b[-1][0] + 1)])


if __name__ == "__main__":
    names = list(SCENARIOS)
    while True:
        my, old = read(MY), read(MAIN)
        match = {obj: agreement(rows, old[obj]) for obj, rows in my.items()}
        print("\nЩо розмітити?")
        for i, name in enumerate(names, 1):
            obj = SCENARIOS[name][1]
            state = "" if obj not in my else f"(готово, збіг {match[obj]:.2f})" if match[obj] >= 0.5 else "(рамки не там, розміть ще раз)"
            print(f"  {i} - {name}", state)
        print("  0 - взяти мої рамки для дослідження")
        answer = input("Номер (Enter - вийти): ").strip()
        if not answer:
            break
        good = {obj: rows for obj, rows in my.items() if match[obj] >= 0.5}
        if answer == "0" and good:
            if not os.path.exists("data/boxes_old.csv"):
                shutil.copy(MAIN, "data/boxes_old.csv")        # копія початкових рамок, робиться один раз
            write(MAIN, {**old, **good})
            print(f"Оновлено {MAIN}: {', '.join(good)}. Тепер запусти tracking.py")
        elif answer.isdigit() and 1 <= int(answer) <= len(names):
            name = names[int(answer) - 1]
            video, obj, first, last, _ = SCENARIOS[name]
            print(f"Обводь: {HINTS[name][0]}")
            rows = mark(video, first, last, HINTS[name][1], old[obj])
            if rows:
                write(MY, {**my, obj: rows})
                print("Збережено")
            else:
                print("Вийшли без збереження цього об'єкта")
        else:
            print("Немає такого пункту або ще немає правильно розмічених об'єктів")
