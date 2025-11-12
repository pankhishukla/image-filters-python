import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load grayscale image
img = cv2.imread(r'example.jpg')
if img is None:
    raise FileNotFoundError("Image not found.")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
# Fourier Transform
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
f = np.fft.fft2(gray)
fshift = np.fft.fftshift(f)
print(img.shape)
# Create High-Pass Filter (HPF)

# Create Homomorphic Filter
rows, cols = gray.shape

rows, cols = gray.shape
crow, ccol = rows//2, cols//2
mask = np.ones((rows, cols), np.uint8)
r = 30  # radius of low-frequency center to block
mask[crow-r:crow+r, ccol-r:ccol+r] = 0

# Apply filter
fshift_filtered = fshift * mask

# Inverse Fourier Transform
f_ishift = np.fft.ifftshift(fshift_filtered)
img_filtered = np.fft.ifft2(f_ishift)
img_filtered = np.abs(img_filtered)

# Normalize for display
img_filtered = cv2.normalize(img_filtered, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# Display
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.imshow(img, cmap='gray')
plt.title('Original')
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(img_filtered, cmap='gray')
plt.title('High-Pass Filtered (Enhanced)')
plt.axis('off')

plt.tight_layout()
plt.show()

# Convert to float and add 1 to avoid log(0)
img_float = gray.astype(np.float32) + 1

# Take logarithm
img_log = np.log(img_float)

# Fourier Transform
f = np.fft.fft2(img_log)
fshift = np.fft.fftshift(f)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# Create Homomorphic Filter
rows, cols = gray.shape
crow, ccol = rows // 2, cols // 2

# Parameters
gamma_l = 0.5  # low-frequency gain (attenuate)
gamma_h = 2.0  # high-frequency gain (amplify)
c = 1          # sharpness
D0 = 30        # cutoff frequency

# Distance matrix
u = np.arange(rows)
v = np.arange(cols)
U, V = np.meshgrid(u - crow, v - ccol, indexing='ij')
D_uv = np.sqrt(U**2 + V**2)

# Homomorphic filter formula
H = (gamma_h - gamma_l) * (1 - np.exp(-c * (D_uv**2 / D0**2))) + gamma_l

# Apply filter
f_filtered = fshift * H

# Inverse Fourier Transform
f_ishift = np.fft.ifftshift(f_filtered)
img_filtered_log = np.fft.ifft2(f_ishift)
img_filtered_log = np.real(img_filtered_log)

# Exponentiate to get final image
img_homomorphic = np.exp(img_filtered_log) - 1

# Normalize to 0-255
img_homomorphic = cv2.normalize(img_homomorphic, None, 0, 255, cv2.NORM_MINMAX)
img_homomorphic = img_homomorphic.astype(np.uint8)

# Display results
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.imshow(img, cmap='gray')
plt.title('Original')
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(img_homomorphic, cmap='gray')
plt.title('Homomorphic Filtered')
plt.axis('off')

plt.tight_layout()
plt.show()

# Convert image to float32
img_float = img.astype(np.float32) + 1  # Avoid log(0)

# Homomorphic filter parameters
gamma_l = 0.5   # low-frequency gain (attenuate illumination)
gamma_h = 2.0   # high-frequency gain (amplify details)
c = 1           # sharpness
D0 = 30         # cutoff frequency

rows, cols, channels = img.shape
crow, ccol = rows // 2, cols // 2

# Distance matrix
u = np.arange(rows)
v = np.arange(cols)
U, V = np.meshgrid(u - crow, v - ccol, indexing='ij')
D_uv = np.sqrt(U**2 + V**2)

# Homomorphic filter formula
H = (gamma_h - gamma_l) * (1 - np.exp(-c * (D_uv**2 / D0**2))) + gamma_l

# Apply filter to each channel
homomorphic_channels = []
for ch in range(channels):
    # Log transform
    channel_log = np.log(img_float[:, :, ch])
    
    # Fourier Transform
    f = np.fft.fft2(channel_log)
    fshift = np.fft.fftshift(f)
    
    # Apply filter
    f_filtered = fshift * H
    
    # Inverse Fourier Transform
    f_ishift = np.fft.ifftshift(f_filtered)
    img_filtered_log = np.fft.ifft2(f_ishift)
    img_filtered_log = np.real(img_filtered_log)
    
    # Exponentiate to get final channel
    img_filtered = np.exp(img_filtered_log) - 1
    homomorphic_channels.append(img_filtered)

# Merge channels
img_homomorphic = cv2.merge(homomorphic_channels)

# Normalize to 0-255 and convert to uint8
img_homomorphic = cv2.normalize(img_homomorphic, None, 0, 255, cv2.NORM_MINMAX)
img_homomorphic = img_homomorphic.astype(np.uint8)

# Display results
plt.figure(figsize=(12,6))
plt.subplot(1,2,1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title('Original Color')
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(cv2.cvtColor(img_homomorphic, cv2.COLOR_BGR2RGB))
plt.title('Homomorphic Filtered (Color)')
plt.axis('off')

plt.tight_layout()
plt.show()


def add_salt_pepper_noise(image, salt_prob=0.02, pepper_prob=0.02):
    noisy = image.copy()
    total_pixels = image.size
    
    # Salt noise (white pixels)
    num_salt = int(total_pixels * salt_prob)
    coords = [np.random.randint(0, i - 1, num_salt) for i in image.shape]
    noisy[coords[0], coords[1]] = 255

    # Pepper noise (black pixels)
    num_pepper = int(total_pixels * pepper_prob)
    coords = [np.random.randint(0, i - 1, num_pepper) for i in image.shape]
    noisy[coords[0], coords[1]] = 0

    return noisy

# Add noise
noisy_img = add_salt_pepper_noise(gray, 0.03, 0.03)

# Show original vs noisy
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.imshow(gray, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(noisy_img, cmap='gray')
plt.title('Salt & Pepper Noise')
plt.axis('off')
plt.show()

# Apply Median Filter
denoised = cv2.medianBlur(noisy_img, 3)  # Try 3, 5, or 7

plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.imshow(noisy_img, cmap='gray')
plt.title('Noisy Image')
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(denoised, cmap='gray')
plt.title('After Median Filter')
plt.axis('off')
plt.show()