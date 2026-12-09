# CS541 Final Project

Video-based classification of 13 CPR errors. The four notebooks contain the implementation and recorded experiment outputs.

| Part | Notebook | Contents |
| --- | --- | --- |
| 1 | [RGB classification](cs541_cpr_videomae2_v2.ipynb) | Frozen VideoMAE V2, training and checkpoint loading, validation thresholds, Kaggle CSV export |
| 2 | [Optical-flow evaluation](part2_optical_flow.ipynb) | RAFT-small inference and comparison with the TV-L1 reference |
| 3 | [Pose evaluation](part3_pose.ipynb) | YOLO11n inference and comparison with the AlphaPose reference |
| 4 | [Multimodal experiments](part4_multimodal.ipynb) | Fusion ablations, training to 60 epochs, extractor comparisons, dropout, last-block fine-tuning and warm-start augmentation |

## Setup

Use Python 3.10 and a Jupyter kernel in the same environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name cs541-cpr
export CPR_DATA="/path/to/your/cs541-challenge"
```

Keep the course files in the local data directory, with `train.csv`, `videos/train`, `videos/test`, `sample_submission.csv`, and `flow_pose_subset` at their documented locations. Launch Jupyter from a terminal that has `CPR_DATA` set or set it in the kernel before the setup cell. The notebooks download public pretrained weights as needed.

Run the Part 1 setup, data and model cells. Enable `RUN_TRAINING` to train a fresh head. For continuation, set `LOAD_CHECKPOINT` and choose the checkpoint in the environment settings. The Kaggle export cell accepts any compatible Part 1 head under the local model-parameter directory. Parts 2 and 3 use the course subset for inference-only comparisons. Run the Part 4 baseline before the optional experiments. For the BlazePose swap, install `mediapipe==0.10.32` and `opencv-contrib-python==4.11.0.86` into the kernel.

After training the Part 4 alternatives and placing the test videos locally, this command exports the VideoMAE + YOLO11n + DIS model's 4,320 predictions in the template's order.

```bash
python export_dis_submission.py --data "$CPR_DATA"
```

The exporter saves progress under `part4_results/alternatives/videomae_yolo_dis`. On compatible hardware, `--half-rgb --half-pose` enable reduced-precision inference. The script checks a sample against the cached validation predictions before exporting. To reproduce the two-clip submission configuration, specify `--clips 0 1 --threshold 0.42 --batch 6 --pose-videos 2 --half-rgb --half-pose`.

The code package includes recorded training and evaluation outputs. Course videos, downloadable model weights, dataset CSVs, model checkpoints and generated submission files are kept in the local data directory. The public feature comparison uses derived pose and flow plots with the source frames omitted.
