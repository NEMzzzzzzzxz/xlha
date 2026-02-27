import cv2
import numpy as np
import matplotlib.pyplot as plt

img_gray = cv2.imread("anh_mau.jpg", cv2.IMREAD_GRAYSCALE)
if img_gray is None:
    print("Lỗi: Không thể mở ảnh")
    exit()

def histogram_equalization(img_gray):
    # B1: Tính histogram
    h_rk = np.zeros(256, dtype=int)
    for i in range(img_gray.shape[0]):
        for j in range(img_gray.shape[1]):
            h_rk[img_gray[i, j]] += 1
    # B2: Tính xác suất p(rk)
    p_rk = h_rk / float(img_gray.size)
    # B3: Tính hàm phân phối tích luỹ c(rk)
    c_rk = np.cumsum(p_rk)
    # B4: Ánh xạ theo công thức sk = round((L-1) * c_rk)
    L = 256
    sk = np.round((L - 1) * c_rk).astype(np.uint8)
    # B5: Tạo ảnh mới
    img_eq = np.zeros_like(img_gray)
    for i in range(img_gray.shape[0]):
        for j in range(img_gray.shape[1]):
            img_eq[i, j] = sk[img_gray[i, j]]
    return img_eq

img_eq = histogram_equalization(img_gray)

cv2.imshow("Anh goc", img_gray)
cv2.imshow("anh can bang histogram", img_eq)
cv2.imwrite(r'D:\Subject\Nam_4\XLA\picture\256_xamcanbang.jpg', img_eq)
cv2.waitKey(0)
cv2.destroyAllWindows()


