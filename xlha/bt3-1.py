import cv2
import numpy as np

# Đọc ảnh
img = cv2.imread("input.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Làm mờ
blur = cv2.GaussianBlur(gray, (5,5), 0)

# Phát hiện biên
edges = cv2.Canny(blur, 50, 150)

cv2.imshow("Edges", edges)
cv2.waitKey(0)
