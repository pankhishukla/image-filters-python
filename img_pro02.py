import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load color image
img = cv2.imread(r'example.jpg')
if img is None:
    raise FileNotFoundError("Image not found.")

# Convert image to float32 to avoid clipping
img_float = img.astype(np.float32)


# Emboss kernel
kernel = np.array([[-2, -1, 0],
                   [-1,  1, 1],
                   [ 0,  1, 2]], dtype=np.float32)

# Apply filter to each channel
embossed_channels = []
for i in range(3):
    embossed = cv2.filter2D(img_float[:,:,i], -1, kernel)
    embossed_channels.append(embossed)

# Merge channels back
embossed_img = cv2.merge(embossed_channels)

# Normalize to 0-255 and convert to uint8
embossed_img = cv2.normalize(embossed_img, None, 0, 255, cv2.NORM_MINMAX)
embossed_img = embossed_img.astype(np.uint8)

# Display
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title('Original')
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(cv2.cvtColor(embossed_img, cv2.COLOR_BGR2RGB))
plt.title('Embossed')
plt.axis('off')

plt.tight_layout()
plt.show()

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = gray.astype(np.float32)
# Normalize to 0-255
embossed = cv2.normalize(embossed, None, 0, 255, cv2.NORM_MINMAX)
embossed = embossed.astype(np.uint8)

# Display original grayscale and embossed image
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.imshow(gray, cmap='gray')
plt.title('Grayscale Original')
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(embossed, cmap='gray')
plt.title('Embossed')
plt.axis('off')

plt.tight_layout()
plt.show()