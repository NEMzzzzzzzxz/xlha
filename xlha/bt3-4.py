import cv2
import numpy as np
import matplotlib.pyplot as plt

# Đọc ảnh xám
image = cv2.imread("anh_mau.jpg", cv2.IMREAD_GRAYSCALE)
if image is None:
    print("Lỗi: Không thể mở ảnh")
    exit()
# Tạo mảng histogram (256 mức xám: 0-255)
hist = np.zeros(256, dtype=int)
# Tính histogram
rows, cols = image.shape
for i in range(rows):
    for j in range(cols):
        pixel_val = image[i,j]
        hist[pixel_val] += 1
# Vẽ histogram
plt.figure()
plt.bar(np.arange(256), hist, width=1.0, color='black')
plt.title("Histogram ảnh xám")
plt.xlabel("Giá trị pixel (0-255)")
plt.ylabel("Số lượng pixel")
plt.show()