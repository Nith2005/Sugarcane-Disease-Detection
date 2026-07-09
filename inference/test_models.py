from ultralytics import YOLO
from pathlib import Path
import shutil

# =========================================================
# PATH SETUP
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

RS_MODEL_PATH = PROJECT_ROOT / "models" / "rs_best.pt"
YLD_MODEL_PATH = PROJECT_ROOT / "models" / "yld_best.pt"

# Change this image name whenever you want to test another image
IMAGE_PATH = BASE_DIR / "input" / "test1.jpeg"

OUTPUT_DIR = BASE_DIR / "test_output"
RS_OUTPUT_DIR = OUTPUT_DIR / "rs_result"
YLD_OUTPUT_DIR = OUTPUT_DIR / "yld_result"

CONF_THRESHOLD = 0.10   # use 0.10 for debugging, later you can change to 0.25


# =========================================================
# HELPER FUNCTION
# =========================================================
def run_model(model_path, image_path, output_dir, run_name):
    print("\n" + "=" * 70)
    print(f"Running {run_name}")
    print("=" * 70)
    print(f"Model : {model_path}")
    print(f"Image : {image_path}")
    print(f"Conf  : {CONF_THRESHOLD}")

    model = YOLO(str(model_path))

    results = model.predict(
        source=str(image_path),
        conf=CONF_THRESHOLD,
        save=True,
        project=str(output_dir),
        name="predict",
        exist_ok=True
    )

    result = results[0]
    boxes = result.boxes

    detection_count = 0 if boxes is None else len(boxes)

    print(f"\n{run_name} detections: {detection_count}")

    if detection_count > 0:
        for i, box in enumerate(boxes):
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = result.names[cls_id]
            print(f"  Detection {i+1}: class={cls_name}, confidence={conf:.4f}")
    else:
        print("  No detections found.")

    # Predicted image saved by ultralytics will be in:
    # output_dir / predict / <image_name>
    saved_image_path = output_dir / "predict" / image_path.name

    print(f"Saved output image: {saved_image_path}")

    return detection_count, saved_image_path


# =========================================================
# MAIN TEST
# =========================================================
def main():
    print("=" * 70)
    print("SUGARCANE MODEL TEST")
    print("=" * 70)

    # Clean old test output if you want a fresh run every time
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------- RS TEST ----------------
    rs_count, rs_image = run_model(
        RS_MODEL_PATH,
        IMAGE_PATH,
        RS_OUTPUT_DIR,
        "Ring Spot (RS) Model"
    )

    # ---------------- YLD TEST ----------------
    yld_count, yld_image = run_model(
        YLD_MODEL_PATH,
        IMAGE_PATH,
        YLD_OUTPUT_DIR,
        "Yellow Leaf Disease (YLD) Model"
    )

    # ---------------- FINAL SUMMARY ----------------
    print("\n" + "=" * 70)
    print("FINAL TEST SUMMARY")
    print("=" * 70)
    print(f"Image tested : {IMAGE_PATH.name}")
    print(f"RS detections  : {rs_count}")
    print(f"YLD detections : {yld_count}")
    print(f"RS output image  : {rs_image}")
    print(f"YLD output image : {yld_image}")
    print("=" * 70)


if __name__ == "__main__":
    main()