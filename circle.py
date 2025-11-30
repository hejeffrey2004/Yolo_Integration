import openslide
import numpy as np
from PIL import Image
import cv2
import os
import json
import math
import csv


def pack_squares_in_circle(cx, cy, R, s):
    squares = []

    # Effective radius for centers
    R_center = R - s / math.sqrt(2)
    if R_center <= 0:
        return []  # square too big to fit even once

    R2_center = R_center * R_center

    # Integer ranges for i, j for grid centers
    i_min = math.ceil(-R / s)
    i_max = math.floor(R / s)
    j_min = math.ceil(-R / s)
    j_max = math.floor(R / s)

    for i in range(i_min, i_max + 1):
        xc = cx + i * s
        for j in range(j_min, j_max + 1):
            yc = cy + j * s

            dx = xc - cx
            dy = yc - cy
            if dx*dx + dy*dy <= R2_center:
                x0 = xc - s/2
                y0 = yc - s/2
                squares.append((x0, y0))

    return squares

def process_svs_folder(folder, output_dir, csv_output_dir, downsample=100, skip_patch=False, skip_exist=False):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(csv_output_dir, exist_ok=True)
    results = {}
    existing_csv = {
        os.path.splitext(f)[0]
        for f in os.listdir(csv_output_dir)
        if f.lower().endswith(".csv")
    }

    for fname in os.listdir(folder):
        if not fname.lower().endswith(".svs"):
            continue
        base = os.path.splitext(fname)[0]
        if skip_exist and base in existing_csv:
            continue

        path = os.path.join(folder, fname)
        slide = openslide.OpenSlide(path)

        level = slide.get_best_level_for_downsample(downsample)
        img = slide.read_region((0,0), level, slide.level_dimensions[level]).convert("RGB")

        down = np.array(img)

        hsv = cv2.cvtColor(down, cv2.COLOR_RGB2HSV) #convert color
        lower_bg = np.array([0, 0, 233], dtype=np.uint8) 
        upper_bg = np.array([180, 60, 255], dtype=np.uint8)
        background_mask = cv2.inRange(hsv, lower_bg, upper_bg) #filter that shows empty space
        tissue_mask = cv2.bitwise_not(background_mask) # invert the filter so it pass non empty space
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_OPEN, kernel)
        tissue_mask = cv2.dilate(tissue_mask, kernel, iterations=1)
        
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

        center_x = w * 0.5
        center_y = h * 0.5
        x = int(center_x)
        y = int(center_y)
        r = min(h, w) // 2 - 10

        if circles is not None:
            predicted_x, predicted_y, predicted_r = circles[0][0]
            tolerance = w * 0.25
            if (
                abs(predicted_x - center_x) <= tolerance
                and abs(predicted_y - center_y) <= tolerance
            ):
                x = int(round(predicted_x))
                y = int(round(predicted_y))
                r = int(round(predicted_r))

        cv2.circle(mask, (x, y), r, 255, -1)

        factor = slide.level_downsamples[level]  # float scale factor vs level 0

        x0 = int(x * factor)
        y0 = int(y * factor)
        r0 = int(r * factor)

        square = []

        square = pack_squares_in_circle(x0, y0, r0, SQUARE_SIZE)

        preview = down.copy()

        cv2.circle(preview, (x, y), r, (255, 0, 0), 8)

        valid_squares = []
        tissue_threshold = 0.1

        if square:
            inv_factor = 1.0 / factor
            max_x = w - 1
            max_y = h - 1
            for coord in square:
                sx = int(round(coord[0] * inv_factor))
                sy = int(round(coord[1] * inv_factor))
                ex = int(round((coord[0] + SQUARE_SIZE) * inv_factor))
                ey = int(round((coord[1] + SQUARE_SIZE) * inv_factor))

                if ex < 0 or ey < 0 or sx >= w or sy >= h:
                    continue

                sx = max(0, min(max_x, sx))
                sy = max(0, min(max_y, sy))
                ex = max(0, min(max_x, ex))
                ey = max(0, min(max_y, ey))

                region = tissue_mask[sy:ey, sx:ex]
                if region.size == 0:
                    continue
                coverage = cv2.countNonZero(region) / region.size
                if coverage < tissue_threshold:
                    continue

                valid_squares.append(coord)

        Image.fromarray(preview).save(os.path.join(output_dir, base + "_preview.png"))

        results[fname] = {"center_x": int(x0), "center_y": int(y0), "radius": int(r0)}

        csv_path = os.path.join(csv_output_dir, f"{base}.csv")
        with open(csv_path, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["x", "y"])
            # after valid_squares is fully populated
            if len(valid_squares) >= 600 and skip_patch:
                squares_to_save = [coord for idx, coord in enumerate(valid_squares) if idx % 2 == 0]
            else:
                squares_to_save = list(valid_squares)

            for coord in squares_to_save:  # draw only what we save
                sx = int(round(coord[0] * inv_factor))
                sy = int(round(coord[1] * inv_factor))
                ex = int(round((coord[0] + SQUARE_SIZE) * inv_factor))
                ey = int(round((coord[1] + SQUARE_SIZE) * inv_factor))
                cv2.rectangle(preview, (sx, sy), (ex, ey), (0, 255, 0), 2)

            writer.writerows((int(coord[0]), int(coord[1])) for coord in squares_to_save)

        Image.fromarray(preview).save(os.path.join(output_dir, base + "_preview.png"))

    with open(os.path.join(output_dir, "circle_coordinates.json"), "w") as f:
        json.dump(results, f, indent=4)

    return results


SQUARE_SIZE = 2048

results = process_svs_folder(
    folder="/datasets/project-tea/cervical/svs_folder",
    output_dir="/datasets/project-tea/cervical/Circle_output_2048",
    csv_output_dir = "/project/aip-xli135/jeff418/Yolo_Integration/Circle_Coord_CSV_2048",
    downsample=100,
    skip_patch = True
)

print(results)
