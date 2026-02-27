import cv2
import numpy as np

# Đọc ảnh màu
img = cv2.imread("anh_mau.jpg")

if img is None:
    print("Khong doc duoc anh")
    exit()

# Tách các kênh màu
B, G, R = cv2.split(img)

# =====================
# 1. BIẾN ĐỔI ĐỘ SÁNG / ĐỘ TỐI
# =====================
# Tăng sáng từng kênh
B_bright = cv2.add(B, 50)
G_bright = cv2.add(G, 30)
R_bright = cv2.add(R, 10)

# Giảm sáng (tối) từng kênh
B_dark = cv2.subtract(B, 50)
G_dark = cv2.subtract(G, 30)
R_dark = cv2.subtract(R, 10)

# =====================
# 2. BIẾN ĐỔI ĐỘ TƯƠNG PHẢN
# =====================
alpha_B = 1.5
alpha_G = 1.2
alpha_R = 1.0

B_contrast = cv2.convertScaleAbs(B, alpha=alpha_B, beta=0)
G_contrast = cv2.convertScaleAbs(G, alpha=alpha_G, beta=0)
R_contrast = cv2.convertScaleAbs(R, alpha=alpha_R, beta=0)

# =====================
# GỘP LẠI THÀNH ẢNH MÀU
# =====================
img_bright = cv2.merge([B_bright, G_bright, R_bright])
img_dark = cv2.merge([B_dark, G_dark, R_dark])
img_contrast = cv2.merge([B_contrast, G_contrast, R_contrast])

# =====================
# HIỂN THỊ KẾT QUẢ
# =====================
cv2.imshow("Anh goc", img)
cv2.imshow("Tang sang theo tung kenh BGR", img_bright)
cv2.imshow("Giam sang (toi) theo tung kenh BGR", img_dark)
cv2.imshow("Tang tuong phan theo tung kenh BGR", img_contrast)

cv2.waitKey(0)
cv2.destroyAllWindows()
