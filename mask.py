import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import openslide
from pathlib import Path
import math
import pyvips

def biggest_inscribed_square_in_circle(cx, cy, r):
    s = int(r / math.sqrt(2) * 2 / 2 * 2)  # largest axis-aligned square
    x0 = int(cx - s // 2)
    y0 = int(cy - s // 2)
    return x0, y0, s

def find_square_in_wsi(svs_path):
    slide = openslide.OpenSlide(svs_path)
    level = slide.level_count - 1
    thumbnail = slide.read_region((0, 0), level, slide.level_dimensions[level]).convert("RGB")

    w, h = thumbnail.size
    scale = 1000 / w
    thumbnail = thumbnail.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    img = np.array(thumbnail)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    blur = cv2.GaussianBlur(gray, (101, 101), 0)

    _, mask_otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # _, mask_manual = cv2.threshold(blur, 210, 255, cv2.THRESH_BINARY_INV)

    mask_to_use = mask_otsu  # try mask_manual if this misses edges

    kernel = np.ones((35, 35), np.uint8)
    mask_closed = cv2.morphologyEx(mask_to_use, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea)

    (x, y), radius = cv2.minEnclosingCircle(largest)
    center, radius = (int(x), int(y)), int(radius)

    x0, y0, s0 = biggest_inscribed_square_in_circle(int(x), int(y), radius)

    output = img.copy()
    cv2.circle(output, center, radius, (0, 255, 0), 6)
    cv2.circle(output, center, 3, (255, 0, 0), 6)
    cv2.rectangle(output, (x0, y0), (x0 + s0, y0 + s0), (255, 255, 0), 6)

    plt.figure(figsize=(16, 10))

    plt.subplot(2, 3, 1); plt.title("Original"); plt.imshow(img); plt.axis("off")
    plt.subplot(2, 3, 2); plt.title("Heavy Blur (101x101)"); plt.imshow(blur, cmap='gray'); plt.axis("off")
    plt.subplot(2, 3, 3); plt.title("Final Circle"); plt.imshow(output); plt.axis("off")

    plt.tight_layout()

    print("center:", center, "radius:", radius)

    # --- 7) Save visualization ---
    save_preview_path =  preview_output_dir_path  / (svs_path.stem + "_preview.jpg")
    Image.fromarray(output).save(save_preview_path)
    print(f"Saved thumbnail visualization → {save_preview_path}")

    down = float(slide.level_downsamples[level])  # pyramid factor from level to level-0
    inv_resize = 1.0 / scale                      # undo your resize to 1000 px
    to_level0 = down * inv_resize                 # thumbnail -> level-0

    x0_lv0 = int(round(x0 * to_level0))
    y0_lv0 = int(round(y0 * to_level0))
    s0_lv0 = int(round(s0 * to_level0))

    # Clamp to slide bounds
    W0, H0 = slide.dimensions
    s0_lv0 = max(1, min(s0_lv0, min(W0 - x0_lv0, H0 - y0_lv0)))
    x0_lv0 = max(0, min(x0_lv0, W0 - s0_lv0))
    y0_lv0 = max(0, min(y0_lv0, H0 - s0_lv0))

    patch_save_path =  real_patches_output_dir_path  / (svs_path.stem + "_patch.tiff")

    img = pyvips.Image.new_from_file(str(svs_path), access="sequential")
    x0, y0, w, h = x0_lv0, y0_lv0, s0_lv0, s0_lv0
    region = img.crop(x0, y0, w, h)
    region.write_to_file(patch_save_path, compression="deflate")

    print(f"Saved full patch → {patch_save_path}")

    slide.close()

def process_all_svs():
    for svs in svs_dir.glob("*.svs"):
        svs_path = svs_dir / svs
        print(f"Processing {svs_path}...")
        find_square_in_wsi(svs_path)


#=======================================================================
# File Path 
#======================================================================
svs_dir = Path("/scratch/jeff418/cervical_svs_dataset")
preview_output_dir_path = Path("/project/aip-xli135/jeff418/Yolo_Integration/square_svs_preview")
real_patches_output_dir_path = Path("/scratch/jeff418/square_svs")

def main():
    process_all_svs()

if __name__ == "__main__":
    main()