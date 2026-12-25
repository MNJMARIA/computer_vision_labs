# Відстеження будь-якого об'єкта, обраного мишкою. Запуск: кнопка Run або python demo.py
# 1. У консолі обери відео. Воно відкриється зупиненим.
# 2. Повзунком frame можна перейти до іншого кадру. Обведи об'єкт мишкою.
# 3. Пробіл - старт або пауза. Цифри 1-6 - увімкнути чи вимкнути метод. Esc - вийти до списку відео.
# Для сценаріїв з еталоном рамка вже задана: досить натиснути пробіл. Біла рамка - еталон, біля методу - його IoU.
# Новий об'єкт можна обвести будь-коли: відео зупиниться саме. Запис: results/demo_<відео>.mp4
import glob
import os

import cv2

import trackers as tr
from tracking import COLORS, LATIN, OUT, PREPARE, SCENARIOS, draw, live, read_boxes, save_video

WINDOW = "Object Tracking"
MAX_FRAMES = 900                                                # довше відео обрізаємо, щоб вистачило пам'яті
prepare = PREPARE["медіана 3x3"]


def load(path):
    """Усі кадри відео в пам'яті: тоді повзунком можна миттєво перейти до будь-якого."""
    cap, frames = cv2.VideoCapture(path), []
    while len(frames) < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        k = 960 / max(frame.shape[:2])
        frames.append(cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else frame)
    cap.release()
    return frames


class Player:
    def __init__(self, frames, names, truth=None, warm=150):
        self.frames, self.names = frames, set(names)
        self.truth = truth or {}                                # еталон: номер кадру -> рамка
        self.warm = warm                                        # скільки попередніх кадрів дати MOG2
        self.index = min(self.truth, default=0)                 # номер кадру на екрані
        self.playing = False                                    # відео відкривається зупиненим
        self.corner = None                                      # кут, з якого почали обводити
        self.saved = []
        self.forget()
        self.scores = {n: [1.0] for n in COLORS} if truth else {}
        if truth:
            self.box = tuple(int(round(v)) for v in truth[self.index])

    def forget(self):
        """Об'єкт ще не обрано."""
        self.box, self.active, self.boxes, self.paths = None, None, {}, {}

    def seek(self, index):
        """Повзунок: перейти до іншого кадру. Старий об'єкт там уже в іншому місці, тому вибір скидаємо."""
        if index != self.index:
            self.index, self.playing = index, False
            self.truth = {}
            self.forget()

    def mouse(self, event, x, y, *_):
        """Кнопку натиснуто - перший кут, рух - рамка розтягується, відпущено - об'єкт обрано."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.playing, self.truth = False, {}                # для нового об'єкта еталона немає
            self.forget()
            self.corner = (x, y)
        elif self.corner and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            (a, b), (h, w) = self.corner, self.frames[0].shape[:2]
            x, y = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
            self.box = (min(a, x), min(b, y), max(a, x), max(b, y))
            if event == cv2.EVENT_LBUTTONUP:
                self.corner = None
                if self.box[2] - self.box[0] < 8 or self.box[3] - self.box[1] < 8:
                    self.box = None                             # випадкове клацання, а не рамка

    def start(self):
        """Усі методи запам'ятовують обраний об'єкт. MOG2 спершу вчить фон за попередніми кадрами."""
        before = [prepare(f) for f in self.frames[max(0, self.index - self.warm):self.index]]
        self.active = tr.make_trackers(before)
        for t in self.active.values():
            t.init(prepare(self.frames[self.index]), self.truth.get(self.index, self.box))
        self.boxes = {n: self.box for n in self.active}
        self.paths = {n: [] for n in self.active}

    def step(self):
        """Наступний кадр: кожен метод сам шукає об'єкт."""
        if self.index + 1 >= len(self.frames) or self.truth and self.index + 1 not in self.truth:
            self.playing = False
            return
        self.index += 1
        frame = prepare(self.frames[self.index])
        for n, t in self.active.items():
            b = self.boxes[n] = t.update(frame)
            if self.truth:
                self.scores[n].append(tr.iou(b, self.truth[self.index]))
            self.paths[n].append((int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)))
        self.saved.append(self.picture(hint=False))

    def key(self, code):
        """Повертає False, коли треба вийти."""
        if code == 27:
            return False
        if code == ord(" "):
            if self.box and self.active is None:
                self.start()
            self.playing = self.active is not None and not self.playing
        if ord("1") <= code <= ord("6"):
            self.names ^= {list(COLORS)[code - ord("1")]}       # є в множині - прибрати, немає - додати
        return True

    def picture(self, hint=True):
        """Кадр із рамками ввімкнених методів і слідом їхніх центрів."""
        out = draw(self.frames[self.index], {n: b for n, b in self.boxes.items() if n in self.names}, self.truth.get(self.index), names=False)
        cv2.rectangle(out, (0, 0), (190 if self.truth else 150, 18 * len(self.names) + 6), (0, 0, 0), -1)
        shown = [n for n in COLORS if n in self.names]
        for row, n in enumerate(shown, 1):
            text = f"{list(COLORS).index(n) + 1} {LATIN.get(n, n)}"          # номер - це клавіша методу
            if self.truth and self.active:
                text += f"  {self.scores[n][-1]:.2f}"              # IoU з еталоном на цьому кадрі
            cv2.rectangle(out, (4, 18 * row - 10), (16, 18 * row), COLORS[n], -1)
            cv2.putText(out, text, (22, 18 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        for n in self.names & set(self.paths):
            for p, q in zip(self.paths[n], self.paths[n][1:]):
                cv2.line(out, p, q, COLORS[n], 1)
        if self.box and self.active is None:
            cv2.rectangle(out, self.box[:2], self.box[2:], (255, 255, 255), 2)
        if hint and not self.playing:
            text = "draw a box with the mouse" if self.box is None else "SPACE - start / continue"
            cv2.rectangle(out, (0, out.shape[0] - 34), (300, out.shape[0]), (0, 0, 0), -1)
            cv2.putText(out, text, (8, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return out

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        h, w = self.frames[0].shape[:2]
        cv2.resizeWindow(WINDOW, int(w * min(1, 800 / h)), min(h, 800))
        cv2.createTrackbar("frame", WINDOW, self.index, len(self.frames) - 1, self.seek)
        cv2.setMouseCallback(WINDOW, self.mouse)
        while cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:        # вікно могли закрити хрестиком
            if self.playing:
                self.step()
                cv2.setTrackbarPos("frame", WINDOW, self.index)
            cv2.imshow(WINDOW, self.picture())
            if not self.key(cv2.waitKey(15) & 0xFF):
                break
        cv2.destroyAllWindows()
        return self.saved


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    while True:
        videos = sorted(glob.glob("data/*.mp4"))
        print("\nОбери відео:")
        for i, path in enumerate(videos, 1):
            print(f"  {i} - {os.path.basename(path)}")
        for i, name in enumerate(SCENARIOS, len(videos) + 1):
            print(f"  {i} - {name}, з еталоном і точністю")
        print("  0 - камера")
        answer = input("Номер (Enter - вийти): ").strip()
        if not answer:
            break
        if answer == "0":
            live("0", ["Лукас-Канаде", "CSRT"])
        elif answer.isdigit() and int(answer) <= len(videos) + len(SCENARIOS):
            number, truth, warm, name = int(answer) - 1, None, 150, ""
            if number < len(videos):
                path = videos[number]
                print("Обведи об'єкт мишкою, далі пробіл.")
            else:
                name = list(SCENARIOS)[number - len(videos)]
                video, obj, first, last, warm = SCENARIOS[name]
                path = f"data/{video}"
                truth = dict(enumerate(read_boxes(obj, first, last), first))
                print("Натисни пробіл. Біла рамка - еталон, число біля методу - IoU на цьому кадрі.")
            print("Методи:", ", ".join(f"{i} - {n}" for i, n in enumerate(COLORS, 1)))
            #player = Player(load(path), ["MeanShift", "Лукас-Канаде", "CSRT"], truth, warm)
            player = Player(load(path), COLORS, truth, warm)
            result = player.run()
            if player.truth and result:
                print("Середній IoU:", " | ".join(f"{n} {sum(v) / len(v):.2f}" for n, v in player.scores.items()))
            if result:
                out = f"{OUT}/demo_{os.path.basename(path)}"
                save_video(out, result)
                print(f"Записано кадрів: {len(result)}. Файл: {out}")
        else:
            print("Немає такого номера")