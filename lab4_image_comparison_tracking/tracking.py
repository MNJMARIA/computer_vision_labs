# ЛР №4, група вимог 2: Object Tracking без глибинного навчання.
# Дослідження шести методів на відео:  python tracking.py            (таблиці, рисунки й відео - у папці results/)
# Відстеження з камери:                python tracking.py --live 0   (0 - номер камери; можна вказати шлях до відео)
#   У вікні виділи об'єкт мишкою і натисни Enter. Клавіші: r - виділити заново, q - вийти. Запис: results/live.mp4
import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import matplotlib.pyplot as plt
import numpy as np

import trackers as tr

SHOW = True                                           # False - лише зберегти рисунки, вікна не відкривати
OUT = "results"
COLORS = {"MeanShift": (0, 165, 255), "CamShift": (0, 0, 255), "Лукас-Канаде": (0, 255, 0),      # BGR
          "MOG2": (255, 0, 255), "KCF": (255, 255, 0), "CSRT": (255, 60, 0)}
LATIN = {"Лукас-Канаде": "Lucas-Kanade"}              # cv2.putText не вміє писати кирилицею

# сценарій: відео, об'єкт у data/boxes.csv, перший і останній кадр, скільки попередніх кадрів дати MOG2 для вивчення фону
SCENARIOS = {
    "кіт": ("cat.mp4", "cat", 0, 360, 0),
    "позашляховик": ("city.mp4", "suv", 100, 268, 60),
    "мікроавтобус": ("city.mp4", "minibus", 245, 390, 60),
    "БРДМ": ("brdm.mp4", "brdm", 0, 82, 0),
    "вантажівка": ("truck.mp4", "truck", 0, 410, 0),
    "чоловік": ("stop.mp4", "man", 135, 300, 135),
    "тролейбус": ("stop.mp4", "trolley", 120, 210, 120),
}

# обробка кадру перед відстеженням
PREPARE = {
    "без обробки": lambda f: f,
    "Гаусс 3x3": lambda f: cv2.GaussianBlur(f, (3, 3), 0),
    "медіана 3x3": lambda f: cv2.medianBlur(f, 3),
    "двосторонній": lambda f: cv2.bilateralFilter(f, 7, 30, 5),
    "Гаусс + CLAHE": lambda f: clahe(cv2.GaussianBlur(f, (3, 3), 0)),
}


def clahe(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ---------- 1. Відео і розмітка ----------
def read_frames(path, first, last):
    """Кадри відео з first по last."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    frames = []
    for i in range(last + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if max(frame.shape[:2]) > 960:                        # рамки в boxes.csv розраховані на зменшені відео
            raise SystemExit(f"{path}: кадр {frame.shape[1]}x{frame.shape[0]}, а потрібна копія до 960 пікселів з архіву ЛР4")
        if i >= first:
            frames.append(frame)
    cap.release()
    return frames


def read_labels(obj):
    """Рамки об'єкта, проставлені вручну: номери кадрів і координати (x0, y0, x1, y1)."""
    with open("data/boxes.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter=";") if r["object"] == obj]
    return [int(r["frame"]) for r in rows], np.array([[float(r[c]) for c in ("x0", "y0", "x1", "y1")] for r in rows])


def read_boxes(obj, first, last):
    """Еталон для кожного кадру: ручні рамки, а між ними - лінійна інтерполяція."""
    keys, boxes = read_labels(obj)
    return np.array([[np.interp(i, keys, c) for c in boxes.T] for i in range(first, last + 1)])


# ---------- 2. Оцінка ----------
def run(tracker, frames, truth):
    """Проганяє трекер по кадрах. Перша рамка береться з еталона, далі метод працює сам."""
    tracker.init(frames[0], truth[0])
    start = time.perf_counter()
    boxes = np.array([truth[0]] + [tracker.update(f) for f in frames[1:]], float)
    fps = (len(frames) - 1) / (time.perf_counter() - start)
    overlap = np.array([tr.iou(b, t) for b, t in zip(boxes, truth)])
    center = lambda b: np.stack([b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]], axis=1) / 2
    error = np.linalg.norm(center(boxes) - center(truth), axis=1)
    return dict(boxes=boxes, curve=overlap, iou=overlap[1:].mean(), success=(overlap[1:] >= 0.5).mean(), error=error[1:].mean(), fps=fps)


def load_scenario(name):
    video, obj, first, last, warm = SCENARIOS[name]
    frames = read_frames(f"data/{video}", first - warm, last)
    return frames[:warm], frames[warm:], read_boxes(obj, first, last)


def evaluate(scenario, prepare, threads=None):
    """Усі шість методів на одному сценарії. threads=1 - по черзі, щоб чесно виміряти швидкість."""
    warm, frames, truth = scenario
    warm, frames = [prepare(f) for f in warm], [prepare(f) for f in frames]
    methods = tr.make_trackers(warm)
    with ThreadPoolExecutor(threads) as pool:
        return dict(zip(methods, pool.map(lambda t: run(t, frames, truth), methods.values())))


def save_table(name, header, rows):
    with open(f"{OUT}/{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f, delimiter=";").writerows([header] + rows)


# ---------- 3. Рисунки й відео ----------
def finish(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=120)
    if not SHOW:
        plt.close(fig)


def draw(frame, boxes, truth=None, names=True):
    out = frame.copy()
    if truth is not None:
        cv2.rectangle(out, *[tuple(int(v) for v in p) for p in (truth[:2], truth[2:])], (255, 255, 255), 2)
    for i, (name, b) in enumerate(boxes.items()):
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COLORS[name], 2)
        if not names:
            continue
        cv2.putText(out, LATIN.get(name, name), (8, 18 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, LATIN.get(name, name), (8, 18 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[name], 1)
    return out


def save_video(path, frames, fps=25):
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        out.write(f)
    out.release()


def view(frame, truth, margin=50):
    """Частина кадру, де рухається об'єкт, з пропорціями 16:9: на повному кадрі малих об'єктів не видно."""
    h, w = frame.shape[:2]
    k = 16 / 9
    x0, y0, x1, y1 = truth[:, 0].min() - margin, truth[:, 1].min() - margin, truth[:, 2].max() + margin, truth[:, 3].max() + margin
    half = min(max((x1 - x0) / 2, (y1 - y0) / 2 * k), w / 2, h / 2 * k)          # половина ширини вирізу
    cx, cy = np.clip((x0 + x1) / 2, half, w - half), np.clip((y0 + y1) / 2, half / k, h - half / k)
    return frame[int(cy - half / k):int(cy + half / k), int(cx - half):int(cx + half)]


def show(ax, pic, title):
    ax.imshow(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB) if pic.ndim == 3 else pic, cmap="gray")
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def curves_figure(final, name):
    fig, axes = plt.subplots(4, 2, figsize=(14, 13), constrained_layout=True)
    axes[-1, -1].axis("off")
    for ax, (sc, res) in zip(axes.ravel(), final.items()):
        for m, r in res.items():
            ax.plot(np.arange(len(r["curve"])) + SCENARIOS[sc][2], r["curve"], color=tuple(c / 255 for c in COLORS[m][::-1]), label=m, lw=1.6)
        ax.axhline(0.5, color="gray", ls="--", lw=1)
        ax.set(title=sc, xlabel="номер кадру", ylabel="IoU з еталоном", ylim=(0, 1.02))
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=9, ncol=2, loc="lower left")
    finish(fig, name)


def insides_figure(prepare, name):
    """Що "бачать" методи: схожість кольору, точки оптичного потоку, рухомі пікселі."""
    names = ("кіт", "мікроавтобус", "тролейбус")
    fig, axes = plt.subplots(3, 4, figsize=(17, 7.6), constrained_layout=True)
    for row, sc in zip(axes, names):
        warm, frames, truth = load_scenario(sc)
        warm, frames = [prepare(f) for f in warm], [prepare(f) for f in frames[:41]]
        color, flow, back = tr.ColorTracker(False), tr.OpticalFlowTracker(), tr.BackgroundTracker(warm)
        color.init(frames[0], truth[0])
        prob = cv2.calcBackProject([cv2.cvtColor(frames[40], cv2.COLOR_BGR2HSV)], [0, 1], color.hist, [0, 180, 0, 256], 1)
        flow.init(frames[40], truth[40])
        points = frames[40].copy()
        for p in flow.points(flow.gray).reshape(-1, 2):
            cv2.circle(points, tuple(int(v) for v in p), 2, (0, 255, 0), -1)
        for f in frames:
            moving = back.model.apply(f, learningRate=back.RATE)
        for ax, title, pic in zip(row, (f"{sc}: кадр", "схожість кольору (MeanShift, CamShift)", "точки (Лукас-Канаде)", "рухомі пікселі (MOG2)"),
                                  (frames[40], prob, points, moving)):
            show(ax, view(pic, truth[:41]), title)
    finish(fig, name)


def labels_figure(name):
    """Перевірка розмітки очима: еталонні рамки на кадрах, де їх проставлено вручну."""
    fig, axes = plt.subplots(len(SCENARIOS), 5, figsize=(17, 14), constrained_layout=True)
    for row, (sc, (video, obj, _, last, _)) in zip(axes, SCENARIOS.items()):
        keys, boxes = read_labels(obj)
        frames = read_frames(f"data/{video}", 0, last)
        for ax, i in zip(row, np.linspace(0, len(keys) - 1, 5).astype(int)):
            show(ax, view(draw(frames[keys[i]], {}, boxes[i]), boxes), f"{sc}, кадр {keys[i]}")
    finish(fig, name)


# ---------- 4. Дослідження ----------
def study():
    """Відео завантажуються по одному, щоб не тримати всі кадри в пам'яті."""
    os.makedirs(OUT, exist_ok=True)
    labels_figure("fig_labels")

    print("=== 1. Обробка кадру: середній IoU шести методів ===")
    trial = {p: {} for p in PREPARE}
    for sc in SCENARIOS:
        data = load_scenario(sc)
        for p, func in PREPARE.items():
            trial[p][sc] = {m: r["iou"] for m, r in evaluate(data, func).items()}
        print(f"  обраховано: {sc}", flush=True)
    rows, mean = [], {}
    for p, res in trial.items():
        by_method = {m: np.mean([v[m] for v in res.values()]) for m in COLORS}
        mean[p] = np.mean(list(by_method.values()))
        rows.append([p] + [f"{v:.2f}" for v in by_method.values()] + [f"{mean[p]:.3f}"])
        print(f"  {p:<16}", " | ".join(f"{m} {v:.2f}" for m, v in by_method.items()), f"| середній {mean[p]:.3f}")
    save_table("table_video_prepare", ["обробка"] + list(COLORS) + ["середній IoU"], rows)
    best = max(mean, key=mean.get)
    print(f"  Обрано: {best}")

    print("\n=== 2. Порівняння методів ===")
    rows, final = [], {}
    fig, axes = plt.subplots(len(SCENARIOS), 4, figsize=(17, 17), constrained_layout=True)
    for row, sc in zip(axes, SCENARIOS):
        data = load_scenario(sc)
        _, frames, truth = data
        final[sc] = evaluate(data, PREPARE[best], threads=1)
        for m, r in final[sc].items():
            rows.append([sc, m, f"{r['iou']:.2f}", f"{r['success']:.0%}", f"{r['error']:.0f}", f"{r['fps']:.0f}"])
            print(f"  {sc:<13} {m:<13} IoU {r['iou']:.2f} | успішних кадрів {r['success']:>4.0%} | похибка центра {r['error']:>4.0f} пікс. | {r['fps']:>5.0f} кадрів/с", flush=True)
        pics = [draw(f, {m: r["boxes"][i] for m, r in final[sc].items()}, truth[i]) for i, f in enumerate(frames)]
        save_video(f"{OUT}/video_{SCENARIOS[sc][1]}.mp4", pics)
        for ax, i in zip(row, np.linspace(0, len(pics) - 1, 4).astype(int)):
            clean = draw(frames[i], {m: r["boxes"][i] for m, r in final[sc].items()}, truth[i], names=False)
            show(ax, view(clean, truth), f"{sc}, кадр {SCENARIOS[sc][2] + i}")
    fig.legend(handles=[plt.Line2D([], [], color=tuple(c / 255 for c in COLORS[m][::-1]), lw=4, label=m) for m in COLORS],
               loc="outside upper center", ncol=6, fontsize=13)
    finish(fig, "fig_tracking")
    save_table("table_tracking", ["сценарій", "метод", "середній IoU", "кадрів з IoU >= 0,5", "похибка центра, пікс.", "кадрів/с"], rows)
    print("\n  У середньому за всіма сценаріями:")
    rows = []
    for m in COLORS:
        v = [np.mean([final[sc][m][k] for sc in final]) for k in ("iou", "success", "error", "fps")]
        rows.append([m, f"{v[0]:.2f}", f"{v[1]:.0%}", f"{v[2]:.0f}", f"{v[3]:.0f}"])
        print(f"  {m:<13} IoU {v[0]:.2f} | успішних кадрів {v[1]:>4.0%} | похибка центра {v[2]:>4.0f} | {v[3]:>5.0f} кадрів/с")
    save_table("table_tracking_mean", ["метод", "середній IoU", "кадрів з IoU >= 0,5", "похибка центра, пікс.", "кадрів/с"], rows)

    curves_figure(final, "fig_curves")
    insides_figure(PREPARE[best], "fig_insides")
    print(f"\nГотово. Рисунки, таблиці й відео: {OUT}/ (біла рамка - еталон)")
    if SHOW:
        plt.show()


# ---------- 5. Камера ----------
def live(source, names, window=True, box=None, limit=None):
    """Відстеження з камери або відеофайлу. box і window=False потрібні для перевірки без екрана."""
    os.makedirs(OUT, exist_ok=True)
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"Не вдалося відкрити відеопотік: {source}")
    prepare, title = PREPARE["медіана 3x3"], "Object Tracking: r - new object, q - exit"
    history, active, saved, times = [], None, [], []
    while limit is None or len(saved) < limit:
        ok, frame = cap.read()
        if not ok:
            break
        if max(frame.shape[:2]) > 960:                                       # великий кадр зменшуємо, щоб встигати
            k = 960 / max(frame.shape[:2])
            frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        ready = prepare(frame)
        if active is None:
            if box is None:
                x, y, w, h = cv2.selectROI(title, frame)
                if w == 0 or h == 0:
                    break
                chosen = (x, y, x + w, y + h)
            else:
                chosen = box
            active = {n: t for n, t in tr.make_trackers(history).items() if n in names}
            for t in active.values():
                t.init(ready, chosen)
            boxes = {n: chosen for n in active}
        else:
            start = time.perf_counter()
            boxes = {n: t.update(ready) for n, t in active.items()}
            times.append(time.perf_counter() - start)
        history = (history + [ready])[-100:]
        saved.append(draw(frame, boxes))
        if window:
            cv2.imshow(title, saved[-1])
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                active = None
    cap.release()
    if window:
        cv2.destroyAllWindows()
    if saved:
        save_video(f"{OUT}/live.mp4", saved)
        speed = 1 / np.mean(times) if times else 0
        print(f"Кадрів: {len(saved)}, швидкість відстеження {speed:.0f} кадрів/с. Запис: {OUT}/live.mp4")
    return len(saved), boxes if saved else {}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Object Tracking без глибинного навчання")
    ap.add_argument("--live", help="номер камери (0) або шлях до відео")
    ap.add_argument("--methods", nargs="+", default=["MeanShift", "Лукас-Канаде", "CSRT"], choices=list(COLORS), help="які методи запустити з камери")
    args = ap.parse_args()
    if args.live is None:
        study()
    else:
        live(args.live, args.methods)
