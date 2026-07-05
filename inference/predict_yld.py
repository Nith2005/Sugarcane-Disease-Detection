from ultralytics import YOLO
from pathlib import Path

# -------------------------------------------------
# PATHS
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

MODEL_PATH = PROJECT_ROOT / "models" / "yld_best.pt"
IMAGE_PATH = BASE_DIR / "input" / "test1.jpeg"   # change if needed
OUTPUT_DIR = BASE_DIR / "output_yld"

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
model = YOLO(str(MODEL_PATH))

# -------------------------------------------------
# RUN PREDICTION
# -------------------------------------------------
results = model.predict(
    source=str(IMAGE_PATH),
    conf=0.25,
    save=True,
    project=str(OUTPUT_DIR),
    name="yld_result"
)

print("YLD prediction completed successfully!")
print(f"Results saved inside: {OUTPUT_DIR}")