import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("anh_mau.jpg")  # ảnh màu
if img is None:
    print("Lỗi: Không thể mở ảnh")
    exit()

def equalize_rgb(img_bgr):
    b, g, r = cv2.split(img_bgr)
    b_eq = cv2.equalizeHist(b)
    g_eq = cv2.equalizeHist(g)
    r_eq = cv2.equalizeHist(r)
    return cv2.merge([b_eq, g_eq, r_eq])

# 2) Cân bằng histogram trong YCrCb: chỉ equalize kênh Y
def equalize_ycrcb(img_bgr):
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_eq = cv2.equalizeHist(y)
    ycrcb_eq = cv2.merge([y_eq, cr, cb])
    return cv2.cvtColor(ycrcb_eq, cv2.COLOR_YCrCb2BGR)

# 3) Cân bằng histogram trong HSV: chỉ equalize kênh V
def equalize_hsv(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v_eq = cv2.equalizeHist(v)
    hsv_eq = cv2.merge([h, s, v_eq])
    return cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)

img_rgb_eq   = equalize_rgb(img)
img_ycrcb_eq = equalize_ycrcb(img)
img_hsv_eq   = equalize_hsv(img)

def bgr2rgb(x): 
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(bgr2rgb(img))
plt.title("Gốc")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(bgr2rgb(img_rgb_eq))
plt.title("Equalize trong RGB (từng kênh)")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(bgr2rgb(img_ycrcb_eq))
plt.title("Equalize trong YCrCb (kênh Y)")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(bgr2rgb(img_hsv_eq))
plt.title("Equalize trong HSV (kênh V)")
plt.axis("off")
plt.tight_layout()
plt.show()

# cv2.imwrite(r'D:\Subject\Nam_4\XLA\picture\256_rgb_equalized.jpg', img_rgb_eq)

# cv2.imshow("Goc", img)
# cv2.imshow("RGB equalized", img_rgb_eq)
# cv2.imshow("YCrCb (Y) equalized", img_ycrcb_eq)
# cv2.imshow("HSV (V) equalized", img_hsv_eq)
# cv2.waitKey(0)
# cv2.destroyAllWindows()