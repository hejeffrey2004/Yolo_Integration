import openslide
import numpy as np
from PIL import Image
import cv2
import os
import json

def process_svs_folder(folder, output_dir, downsample=100):
    os.makedirs(output_dir, exist_ok=True)
    results = {}

    for fname in os.listdir(folder):
        if not fname.lower().endswith(".svs"):
            continue

        path = os.path.join(folder, fname)
        slide = openslide.OpenSlide(path)

        level = slide.get_best_level_for_downsample(downsample)
        img = slide.read_region((0,0), level, slide.level_dimensions[level]).convert("RGB")

        down = np.array(img)
        gray = cv2.cvtColor(down, cv2.COLOR_RGB2GRAY)

        edges = cv2.Canny(gray, 30, 150)

        circles = cv2.HoughCircles(
            edges,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=200,
            param1=50,
            param2=30,
            minRadius=200,
            maxRadius=0
        )

        h, w = gray.shape
        mask = np.zeros_like(gray)

        if circles is not None:
            circles = np.uint16(np.around(circles))
            x, y, r = circles[0][0]
        else:
            x, y = w // 2, h // 2
            r = min(h, w) // 2 - 10

        cv2.circle(mask, (x, y), r, 255, -1)

        preview = down.copy()
        cv2.circle(preview, (x, y), r, (255, 0, 0), 8)

        base = os.path.splitext(fname)[0]

        Image.fromarray(preview).save(os.path.join(output_dir, base + "_preview.png"))

        factor = slide.level_downsamples[level]  # float scale factor vs level 0

        x0 = int(x * factor)
        y0 = int(y * factor)
        r0 = int(r * factor)

        results[fname] = {"center_x": int(x0), "center_y": int(y0), "radius": int(r0)}

    with open(os.path.join(output_dir, "circle_coordinates.json"), "w") as f:
        json.dump(results, f, indent=4)

    return results

results = process_svs_folder(
    folder="/datasets/project-tea/cervical/clam_result_2048",
    output_dir="/datasets/project-tea/cervical/Circle_output",
    downsample=100
)

print(results)

