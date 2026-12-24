# Підготовка даних: суміщення знімків Bing і Landsat та перенесення ручної розмальовки (еталона).
# Запускається один раз: python prepare_data.py
# Читає:   data/bing_kpi_raw.png, data/landsat_kpi_raw.png, data/bing_kpi_raw_pained.png (розмальовка будівель)
#          data/google_kpi_raw.png (скриншот Google Maps, супутник) - необов'язково
# Створює: data/bing_kpi.png, data/landsat_kpi.png, data/google_kpi.png (однакового розміру, та сама територія)
#          data/etalon_mask.png (біла маска будівель у тій самій системі координат)
import cv2
import numpy as np

bing = cv2.imread("data/bing_kpi_raw.png")
landsat = cv2.imread("data/landsat_kpi_raw.png")
painted = cv2.imread("data/bing_kpi_raw_pained.png")
google = cv2.imread("data/google_kpi_raw.png")
if bing is None or landsat is None:
    raise FileNotFoundError("Перевірте, що в папці data є *_raw.png")


def to_gray(img):
    # CLAHE вирівнює контраст, щоб на обох знімках знаходилось більше спільних точок
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)


# 1) SIFT знаходить характерні точки (кути, різкі зміни) і описує їх числами (дескрипторами)
sift = cv2.SIFT_create(6000)
kp1, des1 = sift.detectAndCompute(to_gray(bing), None)
kp2, des2 = sift.detectAndCompute(to_gray(landsat), None)

# 2) Для кожної точки Bing шукаємо найпохожішу точку Landsat.
#    Тест Лове: збіг приймаємо, лише якщо найкращий кандидат помітно кращий за другий
pairs = cv2.BFMatcher().knnMatch(des1, des2, k=2)
good = [m for m, n in pairs if m.distance < 0.8 * n.distance]
src = np.float32([kp1[m.queryIdx].pt for m in good])   # точки на Bing
dst = np.float32([kp2[m.trainIdx].pt for m in good])   # ті самі точки на Landsat

# 3) RANSAC відкидає хибні збіги й знаходить перетворення "масштаб + поворот + зсув".
#    M - матриця 2x3, яка переносить Bing у систему координат Landsat
M, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=5)
print("збігів:", len(good), "| узгоджених:", int(inliers.sum()),
      "| масштаб:", round(float(np.hypot(M[0, 0], M[1, 0])), 3))


def align_to_landsat(img):
    """Те саме суміщення (SIFT + тест Лове + RANSAC) для будь-якого знімка: повертає матрицю 2x3 у систему Landsat."""
    k, d = sift.detectAndCompute(to_gray(img), None)
    ok = [m for m, n in cv2.BFMatcher().knnMatch(d, des2, k=2) if m.distance < 0.8 * n.distance]
    a = np.float32([k[m.queryIdx].pt for m in ok])
    b = np.float32([kp2[m.trainIdx].pt for m in ok])
    matrix, inl = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=5)
    print("збігів:", len(ok), "| узгоджених:", int(inl.sum()))
    return matrix

# 4) Накладаємо Bing на Landsat і лишаємо тільки спільну прямокутну ділянку
h, w = landsat.shape[:2]
bing_warp = cv2.warpAffine(bing, M, (w, h), flags=cv2.INTER_AREA)
valid = cv2.warpAffine(np.full(bing.shape[:2], 255, np.uint8), M, (w, h))
ys, xs = np.where(valid > 250)
x1, x2 = xs.min() + 4, xs.max() - 4
y1, y2 = ys.min() + 4, ys.max() - 4
cv2.imwrite("data/bing_kpi.png", bing_warp[y1:y2, x1:x2])
cv2.imwrite("data/landsat_kpi.png", landsat[y1:y2, x1:x2])
print("збережено знімки:", (x2 - x1, y2 - y1))

# 4б) Google Maps: суміщаємо так само і вирізаємо ту саму ділянку
if google is not None:
    Mg = align_to_landsat(google)
    google_warp = cv2.warpAffine(google, Mg, (w, h), flags=cv2.INTER_AREA)
    cv2.imwrite("data/google_kpi.png", google_warp[y1:y2, x1:x2])
    print("збережено знімок Google")

# 5) Еталон: на розмальованому знімку змінились лише ті пікселі, які замальовано вручну.
#    Різниця між розмальованим і оригінальним знімком = маска будівель
if painted is not None:
    diff = np.abs(painted.astype(int) - bing.astype(int)).max(axis=2)
    mask = ((diff > 35) * 255).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # маску переносимо тим самим перетворенням M; INTER_NEAREST, щоб лишилась суто чорно-білою
    mask_warp = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
    all_buildings = mask_warp[y1:y2, x1:x2]
    cv2.imwrite("data/etalon_all_mask.png", all_buildings)         # усі розфарбовані плями (разом із сусідніми будинками)
    print("збережено розмальовку всіх будівель: частка у кадрі", round(float((all_buildings > 0).mean()), 3))

    # 6) Головний кампус. У розмальовці є й сусідні будинки (житлові, за дорогою, біля залізниці), які НЕ входять до кампусу.
    #    Плями розмальовки пронумеровано зліва направо й зверху вниз (рисунок numbered_etalon.png), а номери плям,
    #    що не належать до головного кампусу КПІ, вказано вручну. Реальна кількість будівель кампусу (ETALON_COUNT у lab2_core.py) = 39.
    NOT_CAMPUS = [1, 3, 6, 11, 13, 16, 17, 18, 25, 29, 36, 37, 41, 54, 55, 56, 57, 58, 59]
    ROI = (400, 0, 1600, 900)                                      # та сама ділянка, що й у lab2_core.py
    rx1, ry1, rx2, ry2 = ROI
    roi = all_buildings[ry1:ry2, rx1:rx2]
    n, labels, stats, centers = cv2.connectedComponentsWithStats((roi > 0).astype(np.uint8), connectivity=8)
    blobs = [i for i in range(1, n) if stats[i, 4] >= 150]         # плями менші за 150 пікселів - це розфарбовані "крихти"
    campus = np.zeros(roi.shape, np.uint8)                         # тільки будівлі кампусу
    outside = np.zeros(roi.shape, np.uint8)                        # сусідні будинки
    for number, i in enumerate(blobs, 1):
        (outside if number in NOT_CAMPUS else campus)[labels == i] = 255
    # територія кампусу = опукла оболонка будівель кампусу (+ невеликий запас) без сусідніх будинків
    pts = cv2.findNonZero(campus)
    region = np.zeros(roi.shape, np.uint8)
    cv2.fillConvexPoly(region, cv2.convexHull(pts), 255)
    region = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    region[cv2.dilate(outside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0] = 0
    full_campus = np.zeros(all_buildings.shape, np.uint8)
    full_region = np.zeros(all_buildings.shape, np.uint8)
    full_campus[ry1:ry2, rx1:rx2] = campus
    full_region[ry1:ry2, rx1:rx2] = region
    # допоміжний рисунок: номери плям розмальовки на знімку Bing, щоб було видно, яка пляма яка.
    # За ним складено список NOT_CAMPUS (червоні контури - будівлі кампусу, сині - сусідні будинки)
    vis = bing_warp[y1:y2, x1:x2][ry1:ry2, rx1:rx2].copy()
    for number, i in enumerate(blobs, 1):
        color = (255, 0, 0) if number in NOT_CAMPUS else (0, 0, 255)
        contours, _ = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, color, 2)
        cv2.putText(vis, str(number), (int(centers[i][0]) - 10, int(centers[i][1]) + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imwrite("numbered_etalon.png", vis)
    cv2.imwrite("data/etalon_mask.png", full_campus)               # еталон = лише будівлі кампусу
    cv2.imwrite("data/campus_mask.png", full_region)               # територія кампусу (поза нею результат не рахується)
    print("плям розмальовки:", len(blobs), "| у кампусі:", len(blobs) - len(NOT_CAMPUS), "| не кампус:", len(NOT_CAMPUS))
    print("збережено еталон кампусу: частка будівель у кадрі", round(float((full_campus[ry1:ry2, rx1:rx2] > 0).mean()), 3))