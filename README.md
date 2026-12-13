# RoadLens: Road Damage Detection Model

![tests](https://github.com/pcs-2114/roadlens-damage-model/actions/workflows/ci.yml/badge.svg)
![model](https://img.shields.io/badge/model-YOLO26n%20·%20TFLite-orange)
![mAP50](https://img.shields.io/badge/val%20mAP%4050-0.533-green)

A lightweight object-detection model that finds **cracks and potholes** in dash-cam frames. It's small enough to run on a phone, and it powers the RoadLens Android app, which records drives and logs road damage as you go.

This repo contains:
- the **training pipeline**, a Colab notebook that goes from the raw dataset to the exported model
- the **trained on-device model** (`road.tflite`) and its metadata
- a **Python CLI and library** (`predict.py`) for running the model on any image
- **tests** that check the model and its post-processing on every push

## Contents

- [Model card](#model-card)
- [Quick start](#quick-start)
- [Use it from Python](#use-it-from-python)
- [Model input and output](#model-input-and-output)
- [Training pipeline](#training-pipeline)
- [Retrain or improve the model](#retrain-or-improve-the-model)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Limitations and next steps](#limitations-and-next-steps)
- [Licence and attribution](#licence-and-attribution)

## Model card

| | |
|---|---|
| **Task** | Object detection of road-surface damage |
| **Architecture** | Ultralytics YOLO26n (nano), fine-tuned from COCO-pretrained weights |
| **Format** | TensorFlow Lite, float32, ~10 MB |
| **Training data** | [RDD2022](https://github.com/sekilab/RoadDamageDetector), United States subset (~4,800 labelled images) |
| **Classes** | `longitudinal_crack` · `transverse_crack` · `alligator_crack` · `pothole` (the four CRDDC classes) |
| **Training** | 640 px, up to 100 epochs, batch 32, early stopping (patience 25), Colab T4 GPU |
| **Validation** | 10% hold-out by file-name hash · **mAP@50 = 0.533** |
| **Default confidence** | 0.30 |
| **Version tag** | `rdd2022-us-yolo26n-v1` |

## Quick start

**Requirements:** Python 3.10 (the `tflite-runtime` wheels target 3.8–3.11), or any Python with full TensorFlow installed.

```bash
git clone https://github.com/pcs-2114/roadlens-damage-model.git
cd roadlens-damage-model
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python predict.py road1.jpg road2.jpg --save annotated/
```

Example output on a frame from a real drive:

```
road1.jpg: 1 detection(s)
   longitudinal_crack   0.49  box=[650, 727, 697, 905]
```

| Flag | Default | Meaning |
|---|---|---|
| `images…` | required | One or more image files |
| `--conf` | `0.30` (from `road.labels.json`) | Minimum confidence to report |
| `--save DIR` | off | Write copies of the images with colour-coded boxes and labels |

Boxes are `[x1, y1, x2, y2]` in pixels of the original image.

## Use it from Python

```python
from PIL import Image
from predict import RoadDamageDetector

detector = RoadDamageDetector()            # loads road.tflite + road.labels.json
for d in detector.detect(Image.open("frame.jpg"), conf=0.3):
    print(d["label"], d["confidence"], d["box"])
# e.g. longitudinal_crack 0.49 [650.2, 727.4, 697.1, 905.0]
```

`detect()` returns a list of dicts sorted by confidence: `{"label": str, "confidence": float, "box": [x1, y1, x2, y2]}`.

## Model input and output

| | Shape | Details |
|---|---|---|
| **Input** | `[1, 3, 640, 640]` float32 | RGB scaled to 0–1, letterboxed to 640×640 with grey (114) padding |
| **Output** | `[1, 8, 8400]` float32 | For each of 8,400 candidate boxes: `cx, cy, w, h` (normalised to the 640 input) then 4 class scores |

The export keeps the raw detection head, because it runs on the phone's GPU delegate. Non-maximum suppression is therefore done afterwards. `predict.py` mirrors what the app does:

1. Letterbox the image to 640×640 and remember the scale and padding.
2. Run the interpreter. Both NCHW and NHWC input layouts are handled.
3. For each candidate take the best class, and drop it if it's below the confidence threshold.
4. Convert `cx, cy, w, h` to corner boxes (scaling to pixels if the output is normalised).
5. Run class-wise NMS (IoU 0.45).
6. Undo the letterbox and clip boxes to the original image size.

## Training pipeline

```mermaid
flowchart LR
    A[RDD2022<br/>13.3 GB · FigShare] --> B[unpack chosen<br/>countries only]
    B --> C[Pascal VOC XML<br/>→ YOLO txt<br/>4 classes kept]
    C --> D[90/10 split<br/>by file-name hash]
    D --> E[train YOLO26n<br/>640 px · T4 GPU]
    E --> F[export TFLite<br/>raw head]
    F --> G[road.tflite +<br/>road.labels.json]
    G --> H[RoadLens<br/>Android app]
```

[`train_road_damage_yolo26n.ipynb`](train_road_damage_yolo26n.ipynb) runs top to bottom in Google Colab (about 1–2 hours on a T4):

1. **Settings:** pick the countries, epochs, image size and version tag.
2. **Download:** fetches the full RDD2022 archive from FigShare (the old per-country S3 links are dead) and unpacks only the chosen countries. Needs about 30 GB of Colab disk.
3. **Convert:** turns Pascal VOC XML into YOLO labels and keeps the four damage classes. Images with no kept object stay in as background examples, which reduces false positives. The train/validation split comes from a hash of the file name, so it's identical between runs and validation scores are comparable.
4. **Train:** fine-tunes `yolo26n.pt`. Watch the per-class metrics at the end: potholes are the rarest class and score lowest.
5. **Export:** writes `road.tflite` and a `road.labels.json` holding the class list, default confidence, version, licence and validation mAP@50, which the app shows in its status panel.

## Retrain or improve the model

- **More data:** add `"Japan"` or `"India"` to `COUNTRIES` in the notebook for many more pothole examples. Always compare validation scores on **US images only**, so the numbers stay comparable.
- **Bigger model:** change `MODEL` to `yolo26s.pt` for better accuracy at a cost in speed.
- **New version:** bump `VERSION`, then replace `road.tflite` and `road.labels.json` here. The tests check that the label count matches the model's output head.

## Project structure

```
roadlens-damage-model/
├── train_road_damage_yolo26n.ipynb   # Colab training + export pipeline
├── road.tflite                       # trained model (TFLite, float32)
├── road.labels.json                  # classes, default confidence, version, mAP@50, licence
├── predict.py                        # CLI + RoadDamageDetector class (pre/post-processing, NMS, drawing)
├── tests/test_model.py               # model/label consistency, inference sanity, NMS
├── requirements.txt
└── .github/workflows/ci.yml
```

## Testing

```bash
pip install pytest
pytest -q
```

| Test | Checks |
|---|---|
| `test_labels_match_model_head` | The label file has the 4 expected classes and the model outputs `4 + 4` channels |
| `test_blank_road_has_no_damage` | A plain grey image produces no detections |
| `test_detections_are_well_formed_at_low_threshold` | Boxes stay inside the image and confidences stay in range |
| `test_nms_removes_overlaps` | Overlapping boxes are suppressed and separate ones are kept |

I also checked `predict.py` against detections that the Android app logged during a real drive. On every frame where the app recorded damage, the CLI found the same class at a similar confidence.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `pip` can't find `tflite-runtime` | Use Python 3.10/3.11, or `pip install tensorflow` instead. `predict.py` falls back to `tensorflow.lite` automatically |
| `AttributeError: _ARRAY_API not found` | `tflite-runtime` needs NumPy 1.x: `pip install "numpy<2"` |
| `Dimension mismatch` when setting the input | You're using a different export. `predict.py` handles `[1,3,640,640]` and `[1,640,640,3]`, but an end-to-end `[1,300,6]` export needs different post-processing |
| No detections on your photos | Lower `--conf` (e.g. 0.2). The model expects a forward-facing road view similar to a dash cam |

## Limitations and next steps

- **Potholes are the weakest class.** RDD2022 has few US pothole examples.
- **mAP@50 of 0.53 is a nano-model baseline**, tuned for speed on a phone.
- **Next steps:** an int8-quantised export for older phones, and a larger model for offline batch analysis.

## Licence and attribution

- The model weights are derived from **Ultralytics YOLO26** and are therefore licensed under **AGPL-3.0**.
- **RDD2022** (Arya et al., Sekimoto Lab) requires attribution under CC BY / CC BY-SA 4.0. Please cite the dataset authors if you use this model.
