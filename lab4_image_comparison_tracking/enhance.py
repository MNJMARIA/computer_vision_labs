# Фільтри й корекції з ЛР №3 (без змін): у ЛР №4 ними готуємо знімки до порівняння.
# Тут лише "цеглинки": фільтри, корекції яскравості й кольору, маски зон. Про будівлі й еталон цей файл нічого не знає.
import cv2
import numpy as np


# ---------- 1. Фільтри ----------
def mean_filter(img, k=5):
    return cv2.blur(img, (k, k))                                       # кожен піксель = середнє сусідів


def gauss_filter(img, k=5):
    return cv2.GaussianBlur(img, (k, k), 0)                            # середнє, де близькі сусіди важать більше


def median_filter(img, k=5):
    return cv2.medianBlur(img, k)                                      # медіана сусідів: прибирає "крапки", межі лишає


def bilateral_filter(img, times=1):
    """Двосторонній фільтр: усереднює лише близьких І схожих за кольором сусідів, тому межі не розмиваються."""
    for _ in range(times):
        img = cv2.bilateralFilter(img, 9, 30, 7)                       # вікно 9, сигма кольору 30, сигма відстані 7
    return img


def nlm_filter(img, h=5):
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 5, 15)     # усереднює схожі ділянки, навіть якщо вони далеко


def mean_shift(img, sp=8, sr=16):
    return cv2.pyrMeanShiftFiltering(img, sp, sr)                      # вирівнює колір усередині однорідних ділянок


def morph_filter(img, k=5):
    """Морфологічний фільтр: закриття прибирає темні деталі, менші за ядро, відкриття - світлі."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)


def unsharp(img, amount=0.8, sigma=2):
    """Підвищення чіткості: знімок + amount * (знімок - його розмита копія)."""
    return cv2.addWeighted(img, 1 + amount, cv2.GaussianBlur(img, (0, 0), sigma), -amount, 0)


# ---------- 2. Корекція яскравості й кольору ----------
def on_lightness(img, func):
    """Застосовує func лише до світлості L (колір не псується): BGR -> Lab -> змінюємо L -> BGR."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = func(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def equalize_table(channel, mask=None):
    """Таблиця заміни яскравостей для вирівнювання гістограми. З маскою гістограма рахується лише по пікселях маски."""
    pixels = channel[mask] if mask is not None else channel.ravel()
    cdf = np.bincount(pixels, minlength=256).cumsum()                  # скільки пікселів не яскравіші за I
    first = cdf[cdf > 0][0]                                            # перше ненульове значення CDF
    return np.clip(np.round((cdf - first) / max(cdf[-1] - first, 1) * 255), 0, 255).astype(np.uint8)


def equalize(img, mask=None):
    return on_lightness(img, lambda L: equalize_table(L, mask)[L])


def clahe(img, clip=2.0, tile=8):
    """CLAHE: вирівнювання гістограми окремо в маленьких ділянках з обмеженням підсилення."""
    return on_lightness(img, lambda L: cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(L))


def gamma(img, g):
    """Гамма-корекція: g < 1 освітлює темні ділянки, g > 1 затемнює."""
    return cv2.LUT(img, np.round((np.arange(256) / 255.0) ** g * 255).astype(np.uint8))


def stretch(img, mask=None, low=2, high=98):
    """Розтягування контрасту: яскравість між перцентилями low і high розтягується на 0...255."""
    def func(L):
        lo, hi = np.percentile(L[mask] if mask is not None else L, [low, high])
        return np.clip((L.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    return on_lightness(img, func)


def flat_field(img, sigma=40):
    """Вирівнювання освітлення: яскравість ділимо на дуже розмите тло."""
    def func(L):
        bg = cv2.GaussianBlur(L.astype(np.float32), (0, 0), sigma)
        return np.clip(L / np.maximum(bg, 1) * bg.mean(), 0, 255).astype(np.uint8)
    return on_lightness(img, func)


def gray_world(img):
    """Баланс білого "сірий світ": середнє кожного каналу підганяємо до спільного середнього (прибирає кольоровий наліт)."""
    means = img[img.max(axis=2) > 8].mean(axis=0)                      # чорну смугу без даних не враховуємо
    return np.clip(img * (means.mean() / means), 0, 255).astype(np.uint8)


def saturation(img, k):
    """Насиченість: k < 1 робить знімок сірішим, k > 1 - барвистішим."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * k, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def transfer_color(gray_img, color_img, gain=1.4):
    """Перенесення кольору: світлість L беремо з одного знімка (трохи освітлюємо), а колір a, b - з іншого, суміщеного з ним."""
    L = cv2.cvtColor(gray_img, cv2.COLOR_BGR2LAB)[..., 0]
    ab = cv2.cvtColor(color_img, cv2.COLOR_BGR2LAB)[..., 1:]
    L = np.clip(L * gain, 0, 255).astype(np.uint8)
    return cv2.cvtColor(np.dstack([L, ab]), cv2.COLOR_LAB2BGR)


# ---------- 3. Маски зон: до яких місць застосовувати обробку ----------
def zone_bright(img, v_pct=60, s_pct=60):
    """Зона "дахи й дороги": світлі пікселі з малою насиченістю кольору."""
    _, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    return (val > np.percentile(val, v_pct)) & (sat <= np.percentile(sat, s_pct))


def zone_dark(img, v_pct=35):
    """Зона "дерева і тінь": найтемніші пікселі."""
    val = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
    return val < np.percentile(val, v_pct)


def in_zone(img, processed, zone, feather=3):
    """Обробка лише в зоні. m - розмита маска зони, щоб не було різкого стику: (1 - m) * знімок + m * оброблений."""
    m = cv2.GaussianBlur(zone.astype(np.float32), (0, 0), feather)[..., None]
    return np.round(img * (1 - m) + processed * m).astype(np.uint8)
