# ЛР №3, група вимог 3: фільтрація і корекція кольору для підрахунку будівель головного кампусу КПІ
# за знімками Landsat Explorer, Bing Maps і Google Maps.
# Файли: lab2_core.py - функції ЛР2 (метрики, методи, векторизація); enhance.py - фільтри, корекції, маски зон;
#        detector.py - пошук будівель за знімком ознак. Цей файл проводить дослідження і порівнює ЛР3 з ЛР2.
# Запуск: python lab3.py (5-15 хв). Таблиці й рисунки - у папці results/, багатокутники - у vector/.
import csv
import itertools
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

import detector as det
import enhance as en
import lab2_core as core

SHOW = True                                           # False - лише зберегти рисунки, вікна не відкривати
OUT = "results"
campus, etalon = core.campus, core.etalon
building, other = etalon & campus, ~etalon & campus   # маски: будівлі кампусу і решта кампусу
sources = {"Landsat": core.landsat, "Bing": core.bing, "Google": core.google}


# ---------- 1. Оцінка обробки ----------
def value(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]


def auc(x):
    """
    AUC: ймовірність, що випадковий піксель будівлі має більше значення ознаки, ніж випадковий піксель решти кампусу.
    0.5 - ознака нічого не розрізняє, 1.0 - розрізняє ідеально. Від порогів не залежить.
    """
    a, b = np.sort(x[building]), np.sort(x[other])
    less = np.searchsorted(b, a, "left")              # скільки пікселів "решти" менші за кожен піксель будівлі
    ties = np.searchsorted(b, a, "right") - less      # рівні значення рахуємо як половину
    return float((less + ties / 2).mean() / b.size)


def edge_ratio(img):
    """Виразність меж: сила межі (градієнт) на контурах будівель, поділена на середню силу межі в решті кампусу."""
    v = value(img).astype(np.float32)
    grad = np.hypot(cv2.Sobel(v, cv2.CV_32F, 1, 0), cv2.Sobel(v, cv2.CV_32F, 0, 1))
    border = cv2.morphologyEx(etalon.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    return float(grad[border & campus].mean() / grad[campus & ~border].mean())


def objects(mask, thr=0.5):
    return core.detection_metrics(mask, thr)["tp"]    # скільки будівель знайдено правильно (перекриття >= thr)


def row_of(img, found):
    m, mask, p = core.pick(found)
    maps = det.feature_maps(img)
    fair = m["iou"] if m["count_acc"] >= 0.95 else m["iou"] * m["count_acc"]     # кількість не в межах 95 % - штраф
    return {"auc_v": auc(maps["V"]), "auc_s": auc(maps["S"]), "auc_tone": auc(maps["тон"]), "edges": edge_ratio(img),
            "iou": m["iou"], "fair": fair, "hold": core.holdout(found), "count": m["count"], "tp": objects(mask)}


def save_table(name, header, rows):
    with open(f"{OUT}/{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f, delimiter=";").writerows([header] + rows)


def study(title, file, recipes, weights=det.WEIGHTS):
    """Застосовує кожну обробку до трьох знімків, шукає будівлі й друкує таблицю. Повертає {назва: {знімок: числа}}."""
    print(f"\n=== {title} ===")
    out, rows = {}, []
    for name, func in recipes.items():
        out[name] = {}
        for src, img in sources.items():
            x = func(img)
            r = out[name][src] = row_of(x, det.search(x, weights))
            rows.append([name, src] + [f"{r[k]:.3f}" for k in ("auc_v", "auc_s", "auc_tone", "edges", "iou", "hold")] + [r["count"], r["tp"]])
            print(f"  {name:<38} {src:<8} AUC: V {r['auc_v']:.2f}, S {r['auc_s']:.2f}, тон {r['auc_tone']:.2f} | межі {r['edges']:.2f} | "
                  f"IoU {r['iou']:.2f} (нові дані {r['hold']:.2f}) | будівель {r['count']:>2} | вірно {r['tp']:>2}", flush=True)
        print(f"  {'':<38} середній IoU {mean_of(out, name):.3f}, на нових даних {mean_of(out, name, 'hold'):.3f}")
    save_table(file, ["обробка", "знімок", "AUC яскравості", "AUC насиченості", "AUC тону", "виразність меж",
                      "IoU", "IoU на нових даних", "будівель", "вірно знайдено"], rows)
    return out


def mean_of(res, name, key="fair"):
    return float(np.mean([r[key] for r in res[name].values()]))


def bootstrap(mask_a, mask_b, size=50, times=2000):
    """
    Чи не випадкова різниця IoU двох масок. Знімок ділимо на квадрати size x size, багато разів випадково вибираємо
    квадрати з поверненням і щоразу рахуємо різницю IoU (b - a). Повертає межі, у які потрапляє 95 % різниць.
    """
    rows = []
    for y, x in itertools.product(range(0, core.H, size), range(0, core.W, size)):
        s = (slice(y, y + size), slice(x, x + size))
        rows.append([f(m[s], etalon[s]).sum() for m in (mask_a, mask_b) for f in (np.logical_and, np.logical_or)])
    rows = np.array(rows)
    rng = np.random.default_rng(0)
    t = rows[rng.integers(0, len(rows), (times, len(rows)))].sum(axis=1)
    return np.percentile(t[:, 2] / t[:, 3] - t[:, 0] / t[:, 1], [2.5, 97.5])


# ---------- 2. Рисунки ----------
CROP = (slice(225, 415), slice(80, 420))              # ділянка, де багато будівель


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def finish(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=130)
    if not SHOW:
        plt.close(fig)


def gallery(img, recipes, name, cols=4):
    rows = -(-len(recipes) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.9 * cols, 2.5 * rows), constrained_layout=True)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, func) in zip(axes.ravel(), recipes.items()):
        ax.imshow(rgb(func(img)[CROP]))
        ax.set_title(title, fontsize=11)
    finish(fig, name)


def histograms(func, name):
    """Гістограми яскравості по масках (верхній ряд) і CDF до та після вирівнювання (нижній ряд)."""
    print("\n=== 1. Гістограми яскравості V по масках ===")
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)
    for (top, low), (src, img) in zip(axes.T, sources.items()):
        for x, style, tag in ((img, ":", "до фільтра"), (func(img), "-", "після")):
            v = value(x)
            for mask, color, label in ((building, "tab:red", "будівлі"), (other, "tab:blue", "решта кампусу")):
                h = cv2.calcHist([v], [0], mask.astype(np.uint8) * 255, [256], [0, 256]).ravel() / mask.sum()
                top.plot(h, style, color=color, label=f"{label}, {tag}")
            print(f"  {src:<8} {tag:<11} середня яскравість: будівлі {v[building].mean():5.1f}, решта {v[other].mean():5.1f} | "
                  f"розкид: {v[building].std():4.1f} і {v[other].std():4.1f} | AUC {auc(v):.3f}")
        top.set(title=src, xlabel="яскравість V", ylabel="частка пікселів", xlim=(0, 255))
        L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
        for y, color, label in ((L, "gray", "оригінал"), (en.equalize_table(L)[L], "tab:green", "вирівнювання"),
                                (en.equalize_table(L, campus)[L], "tab:orange", "вирівнювання за маскою кампусу")):
            low.plot(np.bincount(y[campus], minlength=256).cumsum() / campus.sum(), color=color, label=label)
        low.set(xlabel="світлість L", ylabel="CDF (у кампусі)", xlim=(0, 255))
    axes[0, 0].legend(fontsize=9)
    axes[1, 0].legend(fontsize=9)
    finish(fig, name)


def zones_figure(img, func, name):
    bright, dark = en.zone_bright(img), en.zone_dark(img)
    show = img.copy()
    show[bright] = (0.5 * show[bright] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)     # червоне - світла зона
    show[dark] = (0.5 * show[dark] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)         # синє - темна зона
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for ax, title, pic in zip(axes, ("Google: знімок", "зони: червоне - світла, синє - темна", "після обробки по зонах"),
                              (img, show, func(img))):
        ax.imshow(rgb(pic))
        ax.set_title(title)
        ax.axis("off")
    finish(fig, name)


def features_figure(images, weights, name):
    fig, axes = plt.subplots(3, 5, figsize=(17, 8), constrained_layout=True)
    for row, src in zip(axes, sources):
        pics = dict(det.feature_maps(images[src]))
        pics["знімок ознак " + str(weights[src])] = det.score_map(images[src], weights[src])
        for ax, (title, f) in zip(row, pics.items()):
            ax.imshow(np.where(campus, f, np.nan), cmap="gray", vmin=-2, vmax=2.5)
            ax.set_title(f"{src}: {title}\nAUC {auc(f):.2f}", fontsize=10)
            ax.axis("off")
    finish(fig, name)


def outline(img, mask):
    """Знімок x3: червоний контур - еталон, зелений багатокутник - знайдена будівля."""
    pic = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    cv2.polylines(pic, [p * 3 for p in core.vectorize(etalon, eps=0)], True, (0, 0, 255), 3)
    cv2.polylines(pic, [(p * 3).astype(np.int32) for p in core.vectorize(mask)], True, (0, 255, 0), 3)
    return pic


def result_figure(src, img, final, name):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4), constrained_layout=True)
    for ax, label in zip(axes, ("ЛР2", "ЛР3")):
        m, mask, _, _ = final[(label, src)]
        ax.imshow(rgb(outline(img, mask)))
        ax.set_title(f"{src}, {label}: знайдено {m['count']}, IoU {m['iou']:.2f}, F1 {m['f1']:.2f}, вірно {objects(mask)} з 40", fontsize=13)
        ax.axis("off")
    finish(fig, name)


# ---------- 3. Що досліджуємо ----------
same = lambda im: im
bil3 = lambda im: en.bilateral_filter(im, 3)
med5 = lambda im: en.median_filter(im, 5)
lab2_recipe = lambda im: en.unsharp(en.bilateral_filter(im))       # обробка з ЛР2 (функція improve)

filters = {
    "без обробки": same,
    "усереднення 5x5": en.mean_filter,
    "Гаусс 5x5": en.gauss_filter,
    "медіана 5x5": med5,
    "двосторонній": en.bilateral_filter,
    "двосторонній x3": bil3,
    "NLM": en.nlm_filter,
    "mean-shift": en.mean_shift,
    "морфологічний 5x5": en.morph_filter,
    "підвищення чіткості": en.unsharp,
}
corrections = {
    "без обробки": same,
    "вирівнювання гістограми": en.equalize,
    "вирівнювання за маскою кампусу": lambda im: en.equalize(im, campus),
    "CLAHE": en.clahe,
    "розтягування контрасту": en.stretch,
    "гамма 0.7": lambda im: en.gamma(im, 0.7),
    "гамма 1.4": lambda im: en.gamma(im, 1.4),
    "вирівнювання освітлення": en.flat_field,
    "баланс білого (сірий світ)": en.gray_world,
    "насиченість 0.6": lambda im: en.saturation(im, 0.6),
    "насиченість 1.5": lambda im: en.saturation(im, 1.5),
}
zones = {
    "без обробки": same,
    "чіткість лише у світлій зоні": lambda im: en.in_zone(im, en.unsharp(im), en.zone_bright(im)),
    "CLAHE лише у світлій зоні": lambda im: en.in_zone(im, en.clahe(im), en.zone_bright(im)),
    "медіана 7 лише у темній зоні": lambda im: en.in_zone(im, en.median_filter(im, 7), en.zone_dark(im)),
    "темна: медіана 7, світла: чіткість": lambda im: en.in_zone(en.in_zone(im, en.median_filter(im, 7), en.zone_dark(im)),
                                                                 en.unsharp(im), en.zone_bright(im)),
}
chains = {
    "двосторонній + чіткість (ЛР2)": lab2_recipe,
    "медіана": med5,
    "двосторонній x3": bil3,
    "двосторонній x3 + чіткість": lambda im: en.unsharp(bil3(im)),
    "вирівнювання (маска)": lambda im: en.equalize(im, campus),
    "вирівнювання (маска) + медіана": lambda im: med5(en.equalize(im, campus)),
    "вирівнювання (маска) + Гаусс": lambda im: en.gauss_filter(en.equalize(im, campus)),
    "вирівнювання (маска) + двосторонній": lambda im: en.bilateral_filter(en.equalize(im, campus)),
    "вирівнювання (маска) + двосторонній x3": lambda im: bil3(en.equalize(im, campus)),
    "двосторонній x3 + вирівнювання (маска)": lambda im: en.equalize(bil3(im), campus),
    "медіана + вирівнювання (маска)": lambda im: en.equalize(med5(im), campus),
    "вирівнювання (маска) + медіана + чіткість": lambda im: en.unsharp(med5(en.equalize(im, campus))),
}
ablation = {                                          # внесок ознак: V, S, тон b*, тінь
    "яскравість V": [(1, 0, 0, 0)],
    "V + насиченість S": [(1, 1, 0, 0)],
    "V + тінь": [(1, 0, 0, .5)],
    "V + S + тон": [(1, 1, 1, 0)],
    "S + тон": [(0, 1, 1, 0)],
    "V + S + тон + тінь": [(1, 1, 1, .5)],
}


def main():
    start = time.time()
    os.makedirs(OUT, exist_ok=True)
    histograms(med5, "fig_hist")
    gallery(core.google, filters, "fig_filters", cols=4)
    gallery(core.bing, corrections, "fig_corrections", cols=4)
    zones_figure(core.google, zones["темна: медіана 7, світла: чіткість"], "fig_zones")

    study("2. Фільтри (по одному)", "table_filters", filters)
    study("3. Корекція яскравості й кольору (по одній)", "table_corrections", corrections)
    study("4. Обробка в зонах (по масках)", "table_zones", zones)
    res = study("5. Поєднання кроків", "table_chains", chains)

    # ----- 6. три найкращі поєднання проходять повний перебір з GrabCut, з них обираємо одне для всіх знімків -----
    print("\n=== 6. Три найкращі поєднання + уточнення меж GrabCut ===")
    full = {}
    for name in sorted(chains, key=lambda n: -mean_of(res, n))[:3]:
        full[name] = {src: det.search_refined(chains[name](img)) for src, img in sources.items()}
        print(f"  {name:<38} IoU:", ", ".join(f"{s} {core.pick(f)[0]['iou']:.3f}" for s, f in full[name].items()), flush=True)
    best = max(full, key=lambda n: np.mean([core.pick(f)[0]["iou"] for f in full[n].values()]))
    images = {src: chains[best](img) for src, img in sources.items()}
    print(f"  Обрано: {best}")

    # ----- 7. внесок ознак і порівняння з ЛР2 -----
    print("\n=== 7. Внесок ознак (на обраній обробці, без GrabCut) ===")
    rows = []
    for name, w in ablation.items():
        cells = []
        for src, x in images.items():
            m, mask, _ = core.pick(det.search(x, w))
            cells += [f"{m['iou']:.2f}", m["count"], objects(mask)]
        rows.append([name] + cells)
        print(f"  {name:<22}", " | ".join(f"{s}: IoU {cells[3*i]}, будівель {cells[3*i+1]}, вірно {cells[3*i+2]}" for i, s in enumerate(images)))
    save_table("table_features", ["ознаки"] + [f"{s}: {t}" for s in images for t in ("IoU", "будівель", "вірно")], rows)

    print("\n=== 8. Підсумок: метод правил ЛР2 і знімок ознак ЛР3 ===")
    final, rows = {}, []
    for label in ("ЛР2", "ЛР3"):
        for src, img in sources.items():
            found = core.search_rules(img)[0] if label == "ЛР2" else full[best][src]
            m, mask, p = core.pick(found)
            hold = core.holdout(found)
            final[(label, src)] = (m, mask, p, hold)
            core.show_metrics(f"{label}, {src}", m, hold)
            print(f"{'':<34} вірно знайдено: {objects(mask)} (перекриття >= 50 %), {objects(mask, 0.6)} (>= 60 %) з 40 | параметри {p}", flush=True)
            rows.append([label, src, m["count"], f"{m['count_acc']:.1%}"] + [f"{m[k]:.2f}" for k in ("iou", "f1", "precision", "recall")]
                        + [f"{hold:.2f}", objects(mask), objects(mask, 0.6)])
    save_table("table_final", ["робота", "знімок", "знайдено", "точність кількості", "IoU", "F1", "precision", "recall",
                               "IoU на нових даних", "вірно >=50%", "вірно >=60%"], rows)
    rows = []
    for src in sources:
        a, b = final[("ЛР2", src)], final[("ЛР3", src)]
        lo, hi = bootstrap(a[1], b[1])
        rows.append([src, f"{b[0]['iou'] - a[0]['iou']:+.2f}", f"{lo:+.2f}", f"{hi:+.2f}"])
        print(f"  {src}: приріст IoU {rows[-1][1]}, 95 % інтервал [{lo:+.2f}; {hi:+.2f}] -", "увесь інтервал вище нуля" if lo > 0 else "інтервал містить нуль")
    save_table("table_bootstrap", ["знімок", "приріст IoU", "нижня межа 95 %", "верхня межа 95 %"], rows)
    features_figure(images, {s: final[("ЛР3", s)][2]["weights"] for s in sources}, "fig_features")
    for src, img in sources.items():
        result_figure(src, img, final, f"result_{src}")

    print("\n=== 9. Простий метод ЛР2 (поріг + контури): звичайний знімок і знімок ознак ===")
    rows = []
    for src, img in sources.items():
        score = det.score_map(images[src], final[("ЛР3", src)][2]["weights"])
        gray = np.clip((score + 2) / 5 * 255, 0, 255).astype(np.uint8)              # знімок ознак як звичайне сіре зображення
        for label, x in (("звичайний знімок", img), ("знімок ознак", cv2.merge([gray] * 3))):
            m, mask, _ = core.pick(core.search_threshold(x))
            core.show_metrics(f"Поріг, {label}, {src}", m)
            rows.append([src, label, m["count"], f"{m['iou']:.2f}", f"{m['f1']:.2f}", objects(mask)])
    save_table("table_threshold", ["знімок", "вхід", "знайдено", "IoU", "F1", "вірно"], rows)

    # ----- 10. векторизація і порівняння знімків між собою -----
    print("\n=== 10. Векторизація і порівняння знімків ===")
    rows = []
    for src in sources:
        polys = core.vectorize(final[("ЛР3", src)][1])
        vec, exact = core.rasterize(polys), core.rasterize(core.vectorize(final[("ЛР3", src)][1], eps=0))
        core.save_vector(polys, src)
        rows.append([src, len(polys), f"{np.mean([len(p) for p in polys]):.1f}", f"{(vec & exact).sum() / (vec | exact).sum():.2f}",
                     f"{core.metrics(vec)['iou']:.2f}"])
        print(f"  {src}: багатокутників {rows[-1][1]}, вершин у середньому {rows[-1][2]}, IoU з контурами до спрощення {rows[-1][3]}, з еталоном {rows[-1][4]}")
    save_table("table_vector", ["знімок", "багатокутників", "вершин у середньому", "IoU до/після спрощення", "IoU вектора з еталоном"], rows)
    rows = []
    for a, b in itertools.combinations(sources, 2):
        cells = [(x & y).sum() / (x | y).sum() for x, y in ((final[(l, a)][1], final[(l, b)][1]) for l in ("ЛР2", "ЛР3"))]
        rows.append([f"{a} і {b}"] + [f"{c:.2f}" for c in cells])
        print(f"  збіг контурів {a} і {b}: ЛР2 {cells[0]:.2f}, ЛР3 {cells[1]:.2f}")
    save_table("table_pairs", ["пара", "ЛР2", "ЛР3"], rows)
    nl, nb = (final[("ЛР3", s)][0]["count"] for s in ("Landsat", "Bing"))
    print(f"  Кількість: Landsat {nl}, Bing {nb}, ручний еталон {core.ETALON_COUNT}. Точність Landsat: "
          f"{1 - abs(nl - core.ETALON_COUNT) / core.ETALON_COUNT:.1%} за ручним еталоном, {1 - abs(nl - nb) / nb:.1%} за Bing")

    # ----- 11. додатково: сірому Landsat переносимо колір Bing -----
    print("\n=== 11. Додатково: світлість Landsat + колір Bing ===")
    x = en.transfer_color(images["Landsat"], images["Bing"])
    found = det.search_refined(x)
    m, mask, p = core.pick(found)
    core.show_metrics("Landsat + колір Bing", m, core.holdout(found))
    print(f"{'':<34} вірно знайдено: {objects(mask)} (>= 50 %), {objects(mask, 0.6)} (>= 60 %) | параметри {p}")
    save_table("table_transfer", ["знімок", "знайдено", "IoU", "F1", "IoU на нових даних", "вірно >=50%", "вірно >=60%"],
               [["Landsat + колір Bing", m["count"], f"{m['iou']:.2f}", f"{m['f1']:.2f}", f"{core.holdout(found):.2f}", objects(mask), objects(mask, 0.6)]])
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
    for ax, title, pic in zip(axes, ("Landsat", "Landsat + колір Bing", f"знайдено {m['count']}, IoU {m['iou']:.2f}"),
                              (core.landsat, x, outline(x, mask))):
        ax.imshow(rgb(pic))
        ax.set_title(title)
        ax.axis("off")
    finish(fig, "fig_transfer")
    print(f"\nГотово за {(time.time() - start) / 60:.1f} хв. Рисунки й таблиці: {OUT}/, багатокутники: vector/")
    if SHOW:
        plt.show()


if __name__ == "__main__":
    main()
