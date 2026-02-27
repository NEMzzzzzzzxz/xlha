import cv2
import numpy as np
import matplotlib.pyplot as plt

# Đọc ảnh màu
image = cv2.imread("anh_mau.jpg")
if image is None:
    print("Lỗi: Không thể mở ảnh")
    exit()

h, w, c = image.shape
gray_avg = np.zeros((h, w), dtype=np.uint8)

for i in range(h):
    for j in range(w):
        b, g, r = image[i, j]
        gray_avg[i, j] = (int(b) + int(g) + int(r)) // 3

#cv2.imshow("Color", image)
cv2.imshow("Gray (Average)", gray_avg)
cv2.imwrite(r'D:\Subject\Nam_4\XLA\picture\256_new.jpg', gray_avg) 
cv2.waitKey(0)
cv2.destroyAllWindows()