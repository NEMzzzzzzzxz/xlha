import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

original_img = None
processed_img = None
hsv_img = None   

# ================= HIỂN THỊ ẢNH =================
def show_image(img, label):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_pil = img_pil.resize((300, 300))
    img_tk = ImageTk.PhotoImage(img_pil)
    label.config(image=img_tk)
    label.image = img_tk

# ================= MỞ ẢNH =================
def open_image():
    global original_img, processed_img, hsv_img
    path = filedialog.askopenfilename()
    if path:
        original_img = cv2.imread(path)
        processed_img = original_img.copy()
        hsv_img = None
        show_image(original_img, lbl_original)
        show_image(processed_img, lbl_processed)

# ================= HỆ MÀU =================
def to_hsv():
    global hsv_img, processed_img
    if original_img is None: return
    hsv_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2HSV)
    processed_img = original_img.copy()
    show_image(processed_img, lbl_processed)

def apply_hsv_adjustment():
    global processed_img
    if hsv_img is None: return

    h, s, v = cv2.split(hsv_img.copy())

    hue_val = hue_scale.get()
    sat_val = sat_scale.get()
    val_val = val_scale.get()

    h = (h + hue_val) % 180
    s = cv2.add(s, sat_val)
    v = cv2.add(v, val_val)

    new_hsv = cv2.merge([h, s, v])
    processed_img = cv2.cvtColor(new_hsv, cv2.COLOR_HSV2BGR)

    show_image(processed_img, lbl_processed)

def to_ycbcr():
    global processed_img
    if original_img is None: return
    ycb = cv2.cvtColor(original_img, cv2.COLOR_BGR2YCrCb)
    processed_img = cv2.cvtColor(ycb, cv2.COLOR_YCrCb2BGR)
    show_image(processed_img, lbl_processed)

def to_cmyk():
    global processed_img
    if original_img is None: return
    bgr = original_img.astype(float) / 255
    K = 1 - np.max(bgr, axis=2)
    C = (1 - bgr[:, :, 2] - K) / (1 - K + 1e-6)
    M = (1 - bgr[:, :, 1] - K) / (1 - K + 1e-6)
    Y = (1 - bgr[:, :, 0] - K) / (1 - K + 1e-6)
    processed_img = (np.stack((C, M, Y), axis=2) * 255).clip(0,255).astype(np.uint8)
    show_image(processed_img, lbl_processed)

# ================= ĐIỀU CHỈNH =================
def apply_adjustment():
    global processed_img
    if processed_img is None: return

    brightness = brightness_scale.get()
    contrast = contrast_scale.get()

    processed_img = cv2.convertScaleAbs(processed_img,
                                        alpha=contrast,
                                        beta=brightness)
    show_image(processed_img, lbl_processed)

# ================= MEAN FILTER =================
def mean_filter(img, k=3):
    h, w, c = img.shape
    pad = k // 2
    padded = np.pad(img, ((pad,pad),(pad,pad),(0,0)), mode='reflect')
    output = np.zeros_like(img)

    for ch in range(c):
        for i in range(h):
            for j in range(w):
                region = padded[i:i+k, j:j+k, ch]
                output[i,j,ch] = np.mean(region)

    return output.astype(np.uint8)

def apply_mean_filter():
    global processed_img
    if processed_img is None: return
    k = kernel_scale.get()
    if k % 2 == 0:
        k += 1
    processed_img = mean_filter(processed_img, k)
    show_image(processed_img, lbl_processed)

# ================= MEDIAN FILTER =================
def apply_median_filter():
    global processed_img
    if processed_img is None: return
    k = kernel_scale.get()
    if k % 2 == 0:
        k += 1
    processed_img = cv2.medianBlur(processed_img, k)
    show_image(processed_img, lbl_processed)

# ================= SOBEL =================
def sobel_filter(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    Kx = np.array([[-1,0,1],
                   [-2,0,2],
                   [-1,0,1]])

    Ky = np.array([[-1,-2,-1],
                   [0,0,0],
                   [1,2,1]])

    h, w = gray.shape
    padded = np.pad(gray, 1, mode='reflect')
    output = np.zeros_like(gray, dtype=np.float32)

    for i in range(h):
        for j in range(w):
            region = padded[i:i+3, j:j+3]
            gx = np.sum(Kx * region)
            gy = np.sum(Ky * region)
            output[i,j] = np.sqrt(gx**2 + gy**2)

    output = np.clip(output, 0, 255)
    return cv2.cvtColor(output.astype(np.uint8), cv2.COLOR_GRAY2BGR)

def apply_sobel():
    global processed_img
    if processed_img is None: return
    processed_img = sobel_filter(processed_img)
    show_image(processed_img, lbl_processed)

# ================= CANNY =================
def apply_canny():
    global processed_img
    if processed_img is None: return
    gray = cv2.cvtColor(processed_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    processed_img = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    show_image(processed_img, lbl_processed)

# ================= BLUR =================
def blur_image():
    global processed_img
    if processed_img is None: return
    processed_img = cv2.blur(processed_img, (5, 5))
    show_image(processed_img, lbl_processed)

def gaussian_blur():
    global processed_img
    if processed_img is None: return
    processed_img = cv2.GaussianBlur(processed_img, (5, 5), 0)
    show_image(processed_img, lbl_processed)

# ================= GUI =================
root = tk.Tk()
root.title("Ứng dụng nâng cao chất lượng ảnh")

tk.Button(root, text="Mở ảnh", command=open_image).grid(row=0, column=0, columnspan=4)

tk.Button(root, text="RGB → HSV", command=to_hsv).grid(row=1, column=0)
tk.Button(root, text="RGB → YCbCr", command=to_ycbcr).grid(row=1, column=1)
tk.Button(root, text="RGB → CMYK", command=to_cmyk).grid(row=1, column=2)

brightness_scale = tk.Scale(root, from_=-100, to=100,
                            orient="horizontal", label="Độ sáng")
brightness_scale.grid(row=2, column=0)

contrast_scale = tk.Scale(root, from_=0.5, to=2.0,
                          resolution=0.1,
                          orient="horizontal", label="Tương phản")
contrast_scale.set(1)
contrast_scale.grid(row=2, column=1)

tk.Button(root, text="Áp dụng điều chỉnh",
          command=apply_adjustment).grid(row=2, column=2)

kernel_scale = tk.Scale(root, from_=3, to=11,
                        orient="horizontal", label="Kernel")
kernel_scale.set(3)
kernel_scale.grid(row=3, column=0)

tk.Button(root, text="Mean Filter", command=apply_mean_filter).grid(row=3, column=1)
tk.Button(root, text="Median Filter", command=apply_median_filter).grid(row=3, column=2)
tk.Button(root, text="Sobel Edge", command=apply_sobel).grid(row=3, column=3)

tk.Button(root, text="Canny Edge", command=apply_canny).grid(row=4, column=0)
tk.Button(root, text="Blur", command=blur_image).grid(row=4, column=1)
tk.Button(root, text="Gaussian Blur", command=gaussian_blur).grid(row=4, column=2)

# ===== Thanh chỉnh HSV =====
hue_scale = tk.Scale(root, from_=0, to=180,
                     orient="horizontal", label="Hue")
hue_scale.grid(row=4, column=3)

sat_scale = tk.Scale(root, from_=-100, to=100,
                     orient="horizontal", label="Saturation")
sat_scale.grid(row=5, column=0)

val_scale = tk.Scale(root, from_=-100, to=100,
                     orient="horizontal", label="Value")
val_scale.grid(row=5, column=1)

tk.Button(root, text="Áp dụng HSV",
          command=apply_hsv_adjustment).grid(row=5, column=2)

lbl_original = tk.Label(root, text="Ảnh gốc")
lbl_original.grid(row=6, column=0, columnspan=2)

lbl_processed = tk.Label(root, text="Ảnh sau xử lý")
lbl_processed.grid(row=6, column=2, columnspan=2)

root.mainloop()