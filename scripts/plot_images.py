import cv2
import numpy as np
from matplotlib import pyplot as plt


def linear_filter(p_min, p_max,img_to_filter):
    a = 255/(p_max - p_min)
    b = -a * p_min

    p_out = a * img_to_filter + b
    return np.clip(p_out, 0, 255).astype(np.uint8)

def selective_impulse_median(image, iterations):
    """Replace only impulse pixels (0/255) with a local median."""
    impulse_mask = (image == 0) | (image == 255)
    repaired = image.copy()

    for _ in range(iterations):
        median = cv2.medianBlur(repaired, 3)
        repaired[impulse_mask] = median[impulse_mask]

    return repaired


def exp_op(p_in,r):
    normalized = p_in.astype(np.float32) / 255.0
    return np.clip(255.0 * normalized**r, 0, 255).astype(np.uint8)

def main():
    img = cv2.imread("outputs/lidar_images/reflectivity/1779959346260845.png", cv2.IMREAD_GRAYSCALE)
    
    p_min = np.percentile(img, 5) 
    p_max = np.percentile(img, 95)  

    #denoised = linear_filter(p_min, p_max,img)

    #denoised = exp_op(img, 0.45)
    denoised = selective_impulse_median(img, 3)

    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].imshow(img, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title("Reflectivity denoised")
    axes[1].imshow(denoised, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title("diff")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    plt.show()

    hist, bins = np.histogram(denoised.flatten(), 256, [0,256])
    print("Histogram shape: ", hist.shape)
    print("Bins shape: ", bins.shape)

    plt.figure(figsize=[8,4])
    plt.stem(hist)
    plt.show()


if __name__ == "__main__":
    main()
