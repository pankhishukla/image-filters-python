#Heyy
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
img = cv2.imread('example.jpg')  # or any image

if img is None:
    print("Image not found. Check the path.")
else:
    print("Image loaded successfully.")

if img is None:
    raise FileNotFoundError("Image not found. Check the path.")

# In OpenCV, the default color format for images is BGR (Blue, Green, Red) 
# instead of the more common RGB (Red, Green, Blue) primarily for historical reasons 
# related to the early days of computer vision and the way certain software libraries, 
# like the NVIDIA Toolkit, were designed.

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Display original and grayscale
plt.subplot(1,2,1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title('Original')

plt.subplot(1,2,2)
plt.imshow(gray, cmap='gray')
plt.title('Grayscale')
plt.show()

# Histogram Equalization
eq = cv2.equalizeHist(gray)

plt.subplot(1,2,1)
plt.imshow(gray, cmap='gray')
plt.title('Original')

plt.subplot(1,2,2)
plt.imshow(eq, cmap='gray')
plt.title('Equalized')
plt.show()

# 5x5 Averaging filter
kernel = np.ones((5,5), np.float32) / 25
filtered = cv2.filter2D(gray, -1, kernel)

plt.subplot(1,2,1)
plt.imshow(filtered, cmap='gray')
plt.title('Smoothed Image')

edges = cv2.Canny(gray, 100, 200)
plt.subplot(1,2,2)
plt.imshow(edges, cmap='gray')
plt.title('Canny Edges')
plt.show()

f = np.fft.fft2(gray)
fshift = np.fft.fftshift(f)
magnitude_spectrum = 20 * np.log(np.abs(fshift))

plt.subplot(1,2,1)
plt.imshow(magnitude_spectrum, cmap='gray')
plt.title('Magnitude Spectrum')


rows, cols = gray.shape
crow, ccol = rows//2, cols//2
mask = np.zeros((rows, cols), np.uint8)
r = 30
cv2.circle(mask, (ccol, crow), r, 1, thickness=-1)

# Apply mask and inverse DFT
f = np.fft.fft2(gray)
fshift = np.fft.fftshift(f)
fshift = fshift * mask
ishift = np.fft.ifftshift(fshift)
img_back = np.fft.ifft2(ishift)
img_back = np.abs(img_back)

plt.subplot(1,2,2)
plt.imshow(img_back, cmap='gray')
plt.title('Low Pass Filtered')
plt.show()

# Define different bit depths
bit_depths = [8, 6, 4, 2, 1]
quantized_images = []

for b in bit_depths:
    levels = 2 ** b
    step = 256 // levels

    # Quantize by integer division and then scale back (optional)
    reduced = (gray // step) #* step
    reduced = reduced.astype(np.uint8)

    quantized_images.append((b, reduced))

# ---- First window: Original + first 2 quantized images ----
plt.figure(figsize=(12, 5))
plt.subplot(1, 3, 1)
plt.imshow(gray, cmap='gray', vmin=0, vmax=255)
plt.title('Original (8-bit)')
plt.axis('off')

for idx in range(2):  # first 2 quantized images
    b, q_img = quantized_images[idx]
    plt.subplot(1, 3, idx + 2)
    plt.imshow(q_img, cmap='gray', vmin=0, vmax=255)
    plt.title(f'{b}-bit')
    plt.axis('off')

plt.tight_layout()
plt.show()

# ---- Second window: remaining 3 quantized images ----
plt.figure(figsize=(12, 5))
for idx in range(2, 5):
    b, q_img = quantized_images[idx]
    plt.subplot(1, 3, idx - 1)
    plt.imshow(q_img, cmap='gray', vmin=0, vmax=255)
    plt.title(f'{b}-bit')
    plt.axis('off')

plt.tight_layout()
plt.show()

# List to store each bit plane
bit_planes = []

for i in range(8):
    # Extract the i-th bit plane (0 = LSB)
    bit_plane = np.bitwise_and(gray, 1 << i)
    # Normalize to 0–255 for visualization
    bit_plane = np.uint8(bit_plane != 0) * 255
    bit_planes.append(bit_plane)

# Display all bit planes
plt.figure(figsize=(12, 6))
for i in range(8):
    plt.subplot(2, 4, i+1)
    plt.imshow(bit_planes[i], cmap='gray')
    plt.title(f'Bit Plane {i} (2^{i})')
    plt.axis('off')

plt.tight_layout()
plt.show()

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
# Parameters
alpha_contrast = 1.5 # Contrast control (1.0 = original, >1.0 increases contrast)
beta_brightness = 50    # Brightness control (0 = original, >0 brightens)

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# 1. Original
original = img

# 2. Increased Contrast
contrast_img = cv2.convertScaleAbs(img, alpha=alpha_contrast, beta=0)

# 3. Increased Brightness
brightness_img = cv2.convertScaleAbs(img, alpha=1.0, beta=beta_brightness)

# 4. Increased Contrast and Brightness
contrast_brightness_img = cv2.convertScaleAbs(img, alpha=alpha_contrast, beta=beta_brightness)

# Convert all to RGB for display
contrast_rgb = cv2.cvtColor(contrast_img, cv2.COLOR_BGR2RGB)
brightness_rgb = cv2.cvtColor(brightness_img, cv2.COLOR_BGR2RGB)
contrast_brightness_rgb = cv2.cvtColor(contrast_brightness_img, cv2.COLOR_BGR2RGB)

# Plot
plt.figure(figsize=(12, 8))

plt.subplot(1, 4, 1)
plt.imshow(img_rgb)
plt.title("1. Original")
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(contrast_rgb)
plt.title(f"3. Increased Contrast (α={alpha_contrast})")
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(brightness_rgb)
plt.title(f"4. Increased Brightness (β={beta_brightness})")
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(contrast_brightness_rgb)
plt.title(f"2. Contrast + Brightness (α={alpha_contrast}, β={beta_brightness})")
plt.axis('off')

plt.tight_layout()
plt.show()
