import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# ================== ĐỌC ẢNH ==================
img = cv2.imread("anh2.jpg")
if img is None:
    raise FileNotFoundError("Không tìm thấy ảnh")

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ================== TẠO FIGURE ==================
fig, ax = plt.subplots(2, 3, figsize=(12, 8))
plt.subplots_adjust(bottom=0.35)

# ================== GIÁ TRỊ BAN ĐẦU ==================
threshold_val = 127
brightness_val = 0
contrast_val = 1.0
kernel_val = 5

# ================== HÀM CẬP NHẬT ==================
def update(val):
    threshold = int(slider_thresh.val)
    brightness = int(slider_bright.val)
    contrast = slider_contrast.val
    kernel = int(slider_kernel.val)

    if kernel % 2 == 0:
        kernel += 1

    # Nhị phân
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # Độ sáng + tương phản
    adjusted = cv2.convertScaleAbs(img_rgb,
                                   alpha=contrast,
                                   beta=brightness)

    # Gaussian
    gaussian = cv2.GaussianBlur(img_rgb, (kernel, kernel), 0)

    # Hiển thị
    ax[0,0].imshow(img_rgb)
    ax[0,0].set_title("Ảnh gốc")

    ax[0,1].imshow(binary, cmap='gray')
    ax[0,1].set_title("Ảnh nhị phân")

    ax[0,2].imshow(adjusted)
    ax[0,2].set_title("Sáng & Tương phản")

    ax[1,0].imshow(gaussian)
    ax[1,0].set_title("Gaussian Blur")

    ax[1,1].imshow(gray, cmap='gray')
    ax[1,1].set_title("Ảnh xám")

    ax[1,2].axis('off')

    for i in range(2):
        for j in range(3):
            ax[i,j].axis('off')

    fig.canvas.draw_idle()

update(None)

# ================== TẠO SLIDER ==================
ax_thresh = plt.axes([0.2, 0.25, 0.6, 0.03])
slider_thresh = Slider(ax_thresh, 'Threshold', 0, 255, valinit=threshold_val)

ax_bright = plt.axes([0.2, 0.20, 0.6, 0.03])
slider_bright = Slider(ax_bright, 'Brightness', -100, 100, valinit=brightness_val)

ax_contrast = plt.axes([0.2, 0.15, 0.6, 0.03])
slider_contrast = Slider(ax_contrast, 'Contrast', 0.5, 2.0, valinit=contrast_val)

ax_kernel = plt.axes([0.2, 0.10, 0.6, 0.03])
slider_kernel = Slider(ax_kernel, 'Kernel', 1, 15, valinit=kernel_val)

slider_thresh.on_changed(update)
slider_bright.on_changed(update)
slider_contrast.on_changed(update)
slider_kernel.on_changed(update)

plt.show()