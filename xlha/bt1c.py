import cv2
import numpy as np
import math

img_color = cv2.imread("anh_mau.jpg")

if img_color is None:
    print("Khong doc duoc anh")
    exit()

gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)


negative = 255 - gray


gray_float = gray.astype(np.float32)
c = 255 / np.log(1 + np.max(gray_float))
log_transform = c * np.log(1 + gray_float)
log_transform = np.uint8(log_transform)


gamma = 0.5  
gamma_transform = np.power(gray_float / 255.0, gamma)
gamma_transform = np.uint8(gamma_transform * 255)


cv2.imshow("Anh xam goc", gray)
cv2.imshow("Anh am ban", negative)
cv2.imshow("Anh bien doi log", log_transform)
cv2.imshow("Anh bien doi ham mu (gamma)", gamma_transform)

cv2.waitKey(0)
cv2.destroyAllWindows()
