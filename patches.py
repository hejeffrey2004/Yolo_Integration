from pathlib import Path
import h5py
import pandas as pd
from PIL import Image
import openslide
import numpy as np
from ultralytics import YOLO

#=======================================================================
# Functions for H5 to CSV conversion
#=======================================================================

def h5_2_csv(h5_file_dir : Path, output_dir: Path ):

    with h5py.File(h5_file_dir, "r") as f:
        coords = f["coords"][()]
    
    if coords.ndim == 2:
        cols = ["x", "y"] if coords.shape[1] == 2 else [f"c{i}" for i in range(coords.shape[1])]
    else:
        cols = ["value"]

    df = pd.DataFrame(coords, columns=cols)
    out_csv_dir = output_dir / (h5_file_dir.stem + ".csv")
    df.to_csv(out_csv_dir, index=False)
    print("Saved ->", out_csv_dir)

def full_process_h5_2_csv(coord_h5_dir : Path):
    coord_csv_dir.mkdir(parents=True, exist_ok=True)
    for h5_path in coord_h5_dir.glob("*.h5"):
        try:
            h5_2_csv(h5_path, coord_csv_dir)
        except Exception as e:
            print(f"[skip] {h5_path.name}: {e}")

#=======================================================================
# Functions for YOLO inference on patches
#=======================================================================
     
#trying cut in real time for now
def patch_generator_from_csv(
    svs_path: Path,
    coords_csv: Path,
    patch_size: int = 256,
    level: int = 0
    ):

    """
    Yields one patch image and its (x, y) coordinate at a time
    from the given SVS file and coordinate CSV.

    Each yield: (PIL.Image.Image, (x, y))
    """

    slide = openslide.OpenSlide(str(svs_path))
    df = pd.read_csv(coords_csv)
    preview_dir = (YOLO_result_dir / svs_path.stem)
    preview_dir.mkdir(parents=True, exist_ok=True)
    preview_interval = 10
    preview_dim = min(256, patch_size)

    # normalize column names
    df.columns = [c.lower() for c in df.columns]
    if "x" not in df or "y" not in df:
        raise ValueError("CSV must have 'x' and 'y' columns.")

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        x = int(getattr(row, "x"))
        y = int(getattr(row, "y"))
        patch = slide.read_region((x, y), level, (patch_size, patch_size)).convert("RGB")
        if idx % preview_interval == 0:
            if preview_dim != patch_size:
                preview_img = patch.resize((preview_dim, preview_dim), Image.BILINEAR)
            else:
                preview_img = patch
            preview_path = preview_dir / f"{svs_path.stem}_patch_{idx:05d}.png"
            preview_img.save(preview_path, format="PNG")
        yield patch, (x, y)

    slide.close()

def yolo_infer_single(weights_path, image, imgsz=256, conf=0.15, iou=0.5, device=0, classes=None, half=False):
    """
    Run YOLO on one image (PIL or NumPy array).

    Returns:
      boxes.xyxy   → [x1, y1, x2, y2] per box (in pixel coords)
      boxes.conf   → confidence scores
      boxes.cls    → class indices
    """
    # Convert PIL → NumPy if needed
    if hasattr(image, "convert"):  
        image = np.array(image.convert("RGB"))

    model = YOLO(str(weights_path))
    results = model.predict(
        source=image,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        classes=classes,
        half=half,
        verbose=False
    )[0]

    boxes = results.boxes
    if boxes is None or len(boxes) == 0:
        return None  # no detections

    return {
        "xyxy": boxes.xyxy.cpu().numpy(),
        "conf": boxes.conf.cpu().numpy(),
        "cls": boxes.cls.cpu().numpy().astype(int)
    }

def Yolo_process_patch(svs_path: Path, csv_path: Path):
    records = [] 

    for img, (x, y) in patch_generator_from_csv(svs_path, csv_path, patch_size=patch_org_size):
        img_small = img.resize((256, 256), Image.LANCZOS)
        det = yolo_infer_single(weights_dir, img_small, imgsz=patch_downscale_size, conf=model_conf, device=0, classes=[0])

        if det is not None:
            xyxy = det["xyxy"]
            conf = det["conf"]
            cls  = det["cls"]

            # Each detection → one row
            for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
                records.append({
                    "patch_top_left_x": x,
                    "patch_top_left_y": y,
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2),
                    "conf": float(c),
                    "cls": int(k)
                })
        else:
            # Optionally record empty detections
            records.append({
                "patch_top_left_x": x,
                "patch_top_left_y": y,
                "x1": None,
                "y1": None,
                "x2": None,
                "y2": None,
                "conf": None,
                "cls": None
            })

    # Convert to DataFrame
    df_det = pd.DataFrame(records)

    # Save result
    out_csv_path = YOLO_result_dir / f"{csv_path.stem}_yolo_results.csv"
    df_det.to_csv(out_csv_path, index=False)
    print(f"Saved YOLO detection results to: {out_csv_path}")

def Yolo_process_all_patches(skip_existing):
    for csv_path in coord_csv_dir.glob("*.csv"):
        if skip_existing:
            out_csv_path = YOLO_result_dir / f"{csv_path.stem}_yolo_results.csv"
            if out_csv_path.exists():
                print(f"[skip] YOLO results already exist for {csv_path.name}")
                continue
        svs_path = svs_dir / f"{csv_path.stem}.svs"
        print("start processing:", svs_path.name)
        Yolo_process_patch(svs_path, csv_path)


#=======================================================================
# YOLO result evaluation functions
#=======================================================================
def svs_file_evaluation(yolo_results_dir: Path):
    svs_level_result = []
    for csv_path in yolo_results_dir.glob("*.csv"):
        is_lesion_present = 0
        df = pd.read_csv(csv_path)
        lesion_conf = df["conf"]
        sorted_lesion_conf = lesion_conf.sort_values(ascending=False).reset_index(drop=True)

        max_conf = sorted_lesion_conf.iloc[0] if not sorted_lesion_conf.empty else 0
        num_high_conf_lesions = (lesion_conf >= min_conf_threshold).sum()
        is_lesion_present = 1 if (num_high_conf_lesions >= min_num_conf_pass_threshold and max_conf >= min_conf_threshold) else 0
        svs_level_result.append({
            "svs_file": csv_path.stem.replace("_yolo_results", ""),
            "max_lesion_conf": max_conf,
            "num_high_conf_lesions": num_high_conf_lesions,
            "is_lesion_present": is_lesion_present
        })

    df_result = pd.DataFrame(svs_level_result)
    result_csv = final_result_dir / f'svs_level_evaluation_with_conf_{min_conf_threshold}_num_{min_num_conf_pass_threshold}.csv'
    df_result.to_csv(result_csv, index=False)

    # Extract each column as a list
    svs_file_list = df_result["svs_file"].tolist()
    max_conf_list = df_result["max_lesion_conf"].tolist()
    num_high_conf_list = df_result["num_high_conf_lesions"].tolist()
    is_lesion_present_list = df_result["is_lesion_present"].tolist()

    print(f"Saved SVS-level evaluation to: {yolo_results_dir / f'svs_level_evaluation_with_conf_{min_conf_threshold}_num_{min_num_conf_pass_threshold}.csv'}\n")
    print("svs_file_list:", svs_file_list)
    print("max_conf_list:", max_conf_list)
    print("num_high_conf_list:", num_high_conf_list)
    print("is_lesion_present_list:", is_lesion_present_list)

#=======================================================================
# Parameters and directories
#=======================================================================

# files/folders directories 
coord_h5_dir = Path("/datasets/project-tea/cervical/clam_result_2048/patches")
coord_csv_dir = Path("/project/aip-xli135/jeff418/Yolo_Integration/Circle_Coord_CSV_1024")
svs_dir = Path("/datasets/project-tea/cervical/svs_folder")
weights_dir = "/project/aip-xli135/jeff418/Yolo_Integration/weights/best.pt"
YOLO_result_dir = Path("/project/aip-xli135/jeff418/Yolo_Integration/YOLO_result_1024_128")
final_result_dir = Path("/project/aip-xli135/jeff418/Yolo_Integration/final_result_1024_128_circle")

# parameters
patch_org_size = 1024 # will be use to cut the patch
patch_downscale_size = 128
model_conf = 0.15
skip_existing = False

min_conf_threshold = 0.90
min_num_conf_pass_threshold = 3

#=======================================================================
# Main execution
#=======================================================================

def main():
    #full_process_h5_2_csv(coord_h5_dir) #we do not need this if we are using the circle method
    Yolo_process_all_patches(skip_existing)
    svs_file_evaluation(YOLO_result_dir)


if __name__ == "__main__":
    main()
 
