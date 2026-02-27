import cv2
import numpy as np
import matplotlib.pyplot as plt

IMG_PATH = r"bienso.jpg"
img = cv2.imread(IMG_PATH, 0)
if img is None:
    raise FileNotFoundError("Không đọc được ảnh")

sx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3) 
sy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3) 

EDGE_MODE = "both"  
if EDGE_MODE == "vertical":
    edges = np.abs(sx)
elif EDGE_MODE == "horizontal":
    edges = np.abs(sy)
else:
    edges = np.abs(sx) + np.abs(sy)

edges = cv2.normalize(edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

TH = 60

_, edge_bin = cv2.threshold(edges, TH, 255, cv2.THRESH_BINARY)

# Làm sạch + nối nét chữ
k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
edge_bin = cv2.morphologyEx(edge_bin, cv2.MORPH_CLOSE, k, iterations=2)

# Kết quả nhị phân:
# Dùng mask edge_bin để giữ vùng có chữ (lọc bớt nền/đối tượng không phải chữ)
text_only = cv2.bitwise_and(edge_bin, edge_bin)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(img, cmap="gray")
plt.title("Ảnh gốc")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(text_only, cmap="gray")
plt.title("Vùng chữ (nhị phân)")
plt.axis("off")
plt.tight_layout()
plt.show()
