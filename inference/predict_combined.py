from ultralytics import YOLO
from pathlib import Path

# -------------------------------------------------
# PATHS
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

RS_MODEL_PATH = PROJECT_ROOT / "models" / "rs_best.pt"
YLD_MODEL_PATH = PROJECT_ROOT / "models" / "yld_best.pt"

IMAGE_PATH = BASE_DIR / "input" / "test1.jpeg"   # change if needed

RS_OUTPUT_DIR = BASE_DIR / "output_combined"
YLD_OUTPUT_DIR = BASE_DIR / "output_combined"

# -------------------------------------------------
# LOAD MODELS
# -------------------------------------------------
rs_model = YOLO(str(RS_MODEL_PATH))
yld_model = YOLO(str(YLD_MODEL_PATH))

# -------------------------------------------------
# RUN RS PREDICTION
# -------------------------------------------------
rs_results = rs_model.predict(
    source=str(IMAGE_PATH),
    conf=0.25,
    save=True,
    project=str(RS_OUTPUT_DIR),
    name="rs_result"
)

# -------------------------------------------------
# RUN YLD PREDICTION
# -------------------------------------------------
yld_results = yld_model.predict(
    source=str(IMAGE_PATH),
    conf=0.25,
    save=True,
    project=str(YLD_OUTPUT_DIR),
    name="yld_result"
)

# -------------------------------------------------
# COUNT DETECTIONS
# -------------------------------------------------
rs_count = len(rs_results[0].boxes) if rs_results and rs_results[0].boxes is not None else 0
yld_count = len(yld_results[0].boxes) if yld_results and yld_results[0].boxes is not None else 0

print("\n===== COMBINED PREDICTION SUMMARY =====")
print(f"Image: {IMAGE_PATH.name}")
print(f"RS detections : {rs_count}")
print(f"YLD detections: {yld_count}")
print(f"RS result saved  to: {RS_OUTPUT_DIR / 'rs_result'}")
print(f"YLD result saved to: {YLD_OUTPUT_DIR / 'yld_result'}")
print("Combined prediction completed successfully!")