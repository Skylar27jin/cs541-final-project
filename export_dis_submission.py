"""Export the VideoMAE + YOLO11n + DIS predictions in official Kaggle order."""
import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=Path(os.environ.get("CPR_DATA", Path.cwd())))
parser.add_argument("--notebook", type=Path, default=Path(__file__).with_name("part4_multimodal.ipynb"))
parser.add_argument("--half-rgb", action="store_true")
parser.add_argument("--half-pose", action="store_true")
parser.add_argument("--clips", type=int, nargs="+", help="Zero-based subset of the three original clip positions")
parser.add_argument("--threshold", type=float, help="Override the checkpoint’s decision threshold")
parser.add_argument("--batch", type=int, default=4)
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--pose-videos", type=int, default=1, help="Group same-size videos for the YOLO forward")
parser.add_argument("--benchmark", type=int, help="Compare YOLO grouping on this many test videos and exit")
parser.add_argument("--output-copy", type=Path)
arguments = parser.parse_args()
notebook = json.loads(arguments.notebook.read_text())
cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"}
os.environ["CPR_DATA"] = str(arguments.data.resolve())
for cell, stop in (("setup", "config_path.write_text"), ("extract", "\nextract_all()"),
                   ("train", "\ntrain_data = CachedClips"),
                   ("alternative-extraction", "\nRUN_ALTERNATIVE_EXTRACTION")):
    source, marker, _ = cells[cell].partition(stop)
    if not marker:
        raise ValueError(f"Unable to locate end of {cell} definitions")
    exec(compile(source, f"{arguments.notebook.name}:{cell}", "exec"))

folder = OUTPUT / "alternatives/videomae_yolo_dis"
checkpoint_path = folder / "best.pt"
state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
config = {**FEATURE_CONFIG, "flow": ALT_MODELS["flow"]}
config.pop("flow_updates")
if (state["variant"] != "videomae_yolo_dis" or not (state["uses_pose"] and state["uses_flow"])
        or state["label_cols"] != LABELS or state["feature_config"] != config):
    raise ValueError("Checkpoint settings do not match VideoMAE + YOLO11n + DIS")
template_path = ROOT / "sample_submission.csv"
template = pd.read_csv(template_path, dtype={"video_id": str})
columns = template.columns.tolist()
if columns[0] != "video_id" or set(columns[1:]) != set(LABELS):
    raise ValueError("Submission template must contain the 13 CPR error columns.")
if len(template) != 4320 or template["video_id"].isna().any() or not template["video_id"].is_unique:
    raise ValueError("Submission template must contain 4,320 unique video IDs.")
ids = template["video_id"].tolist()
paths = [ROOT / "videos/test" / f"{video}.mp4" for video in ids]
missing = [path.name for path in paths if not path.is_file()]
if missing:
    raise FileNotFoundError(f"{len(missing)} test videos missing, including {missing[:3]}")
clip_indices = tuple(arguments.clips if arguments.clips is not None else range(CLIPS))
if not clip_indices or len(set(clip_indices)) != len(clip_indices) or not all(0 <= c < CLIPS for c in clip_indices):
    raise ValueError("Clip indices must be unique and within the trained clip positions.")
num_clips = len(clip_indices)
threshold = float(state["threshold"] if arguments.threshold is None else arguments.threshold)
if not 0 <= threshold <= 1:
    raise ValueError("Expected a probability threshold between zero and one.")
suffix = "" if clip_indices == tuple(range(CLIPS)) else "_clips_" + "".join(map(str, clip_indices))
torch.set_num_threads(1)
rgb, pose, raft, raft_transform = load_extractors()
del raft, raft_transform
dtype = torch.float16 if arguments.half_rgb and DEVICE.type in ("cuda", "mps") else torch.float32
pose_half = arguments.half_pose and DEVICE.type in ("cuda", "mps")
rgb = rgb.to(dtype=dtype)
head = Fusion(True, True).to(DEVICE).eval()
head.load_state_dict(state["state_dict"])
worker = threading.local()
print(f"VideoMAE + YOLO11n + DIS | epoch {state['epoch']} | threshold {threshold:g} | 4,320 videos | "
      f"{DEVICE} | RGB {dtype}, YOLO FP16 {pose_half}, {arguments.batch} videos per batch | clips {clip_indices}", flush=True)


def flow_extractor():
    if not hasattr(worker, "dis"):
        worker.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return worker.dis


@torch.inference_mode()
def decode(path):
    clips, _ = read_clips(path)
    clips = [clips[i] for i in clip_indices]
    stack = torch.stack([
        preprocess(torch.from_numpy(np.ascontiguousarray(clip[..., ::-1])).permute(0, 3, 1, 2))
        .permute(1, 0, 2, 3)
        for clip in clips
    ])
    dis = flow_extractor()
    flows = np.stack([dis_features(dis, clip) for clip in clips]).astype(np.float16)
    return clips, stack, flows


def pose_for_video(predictions):
    out = np.zeros((num_clips, FRAMES, 17, 3), dtype=np.float32)
    for c in range(num_clips):
        previous = None
        for i, result in enumerate(predictions[c * FRAMES:(c + 1) * FRAMES]):
            if result.keypoints is None or not len(result.keypoints):
                continue
            raw_boxes = result.boxes.data.cpu().numpy()
            boxes, confidence = raw_boxes[:, :4], raw_boxes[:, -2]
            choice = int(np.argmax(confidence if previous is None else confidence + box_overlap(boxes, previous)))
            previous = boxes[choice]
            keypoints = result.keypoints.data[choice].cpu().numpy()
            points, scores = keypoints[:, :2], keypoints[:, 2]
            size = np.maximum(previous[2:] - previous[:2], 1)
            valid = (scores >= .25) & np.isfinite(points).all(axis=1)
            out[c, i, valid, :2] = (points[valid] - previous[:2]) / size
            out[c, i, valid, 2] = scores[valid]
    return out.reshape(num_clips, FRAMES, 51)


def pose_for_batch(videos, group_size):
    items = [None] * len(videos)
    by_shape = {}
    for index, clips in enumerate(videos):
        by_shape.setdefault(clips[0][0].shape, []).append(index)
    for indices in by_shape.values():
        for start in range(0, len(indices), group_size):
            group = indices[start:start+group_size]
            raw = pose.predict(
                [frame for index in group for clip in videos[index] for frame in clip],
                device=str(DEVICE), quantize=16 if pose_half else 32, imgsz=640, conf=.25, verbose=False,
            )
            samples = num_clips * FRAMES
            for i, index in enumerate(group):
                items[index] = pose_for_video(raw[i*samples:(i+1)*samples])
    return np.stack(items)


@torch.inference_mode()
def infer_batch(batch, pose_group=None):
    clips, tensors, flows = zip(*batch)
    pose_features = torch.from_numpy(pose_for_batch(clips, pose_group or arguments.pose_videos)).to(DEVICE)
    rgb_features = rgb.forward_features(torch.cat(tensors).to(DEVICE, dtype=dtype)).float().reshape(len(batch),num_clips,768)
    flow_features = torch.from_numpy(np.stack(flows)).to(DEVICE, dtype=torch.float32)
    return head(rgb_features, pose_features, flow_features).sigmoid().cpu().numpy()


if arguments.benchmark:
    reference = None
    with ThreadPoolExecutor(max_workers=arguments.workers) as pool:
        sample = paths[:arguments.benchmark]
        for group_size in (1, 2, 3):
            started = time.monotonic()
            batches = (sample[i:i+arguments.batch] for i in range(0,len(sample),arguments.batch))
            result = np.concatenate([infer_batch(list(pool.map(decode,batch)),group_size) for batch in batches])
            elapsed = time.monotonic() - started
            if reference is None:
                reference = result
            changed = np.count_nonzero((result >= threshold) != (reference >= threshold))
            print(f"Grouping {group_size} videos | {elapsed/len(sample):.3f} s/video | "
                  f"{changed} changed binary labels | max diff {np.abs(result-reference).max():.5f}", flush=True)
    raise SystemExit

# Replay several real validation examples against the saved FP32 validation predictions.
validation = CachedClips(val_rows, flow_cache=ALT_CACHE / "flow")
positions = list(range(0, len(validation), max(1,len(validation)//8)))[:8]
validation_ids = [validation.ids[i] for i in positions]
check_paths = [ROOT / "videos/train" / f"{video}.mp4" for video in validation_ids]
check = []
with ThreadPoolExecutor(max_workers=arguments.workers) as pool:
    for i in range(0, len(check_paths), arguments.batch):
        check.append(infer_batch(list(pool.map(decode, check_paths[i:i+arguments.batch]))))
check = np.concatenate(check)
with torch.inference_mode():
    cached_probs = torch.cat([
        head(*(tensor[i:i+TRAIN_BATCH, list(clip_indices)].to(DEVICE) for tensor in validation.features))
        .sigmoid().cpu()
        for i in range(0, len(validation), TRAIN_BATCH)
    ]).numpy()
original = cached_probs[positions]
validation_f1 = f1_by_threshold(validation.labels.numpy(), cached_probs, np.array([threshold])).mean()
print(f"Validation Macro-F1 with selected clip positions and threshold: {validation_f1:.6f}", flush=True)
del validation
delta = np.abs(check-original)
changed = int(np.count_nonzero((check >= threshold) != (original >= threshold)))
print(f"Replay {len(check_paths)} validation videos | mean/max probability diff {delta.mean():.5f}/{delta.max():.5f} | "
      f"{changed} different binary labels", flush=True)
if delta.mean() > .02 or changed > 3:
    raise ValueError("Inference replay differs materially from the saved validation outputs")

scratch = folder / f"test_probabilities{suffix}.partial.npz"
identity = hashlib.sha256(checkpoint_path.read_bytes() + template_path.read_bytes()
                          + f"rgb={dtype};pose_half={pose_half};clips={clip_indices};pose_batch=grouped".encode()).hexdigest()
probabilities = np.empty((len(ids), len(LABELS)), dtype=np.float32)
completed = 0
if scratch.exists():
    with np.load(scratch, allow_pickle=False) as saved:
        if saved["identity"].item() == identity:
            previous = saved["probabilities"]
            if previous.ndim != 2 or not 0 < len(previous) <= len(ids) or previous.shape[1] != len(LABELS):
                raise ValueError("Invalid saved inference progress.")
            completed = len(previous)
            probabilities[:completed] = previous
initial = completed
started = time.monotonic()
print(f"Resume point {completed:,}/4,320", flush=True)
with ThreadPoolExecutor(max_workers=arguments.workers) as pool:
    pending = [pool.submit(decode, path) for path in paths[completed:completed+arguments.batch]]
    next_check = completed + 40
    while pending:
        batch = [future.result() for future in pending]
        end = completed + len(batch)
        pending = [pool.submit(decode, path) for path in paths[end:end+arguments.batch]]
        predictions = infer_batch(batch)
        if not np.isfinite(predictions).all():
            raise ValueError(f"Non-finite test predictions at row {completed + 1}")
        probabilities[completed:end] = predictions
        completed = end
        if completed == initial + len(batch) or completed >= next_check or completed == len(ids):
            temporary = scratch.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, identity=identity, probabilities=probabilities[:completed])
            temporary.replace(scratch)
            elapsed = time.monotonic() - started
            eta = elapsed / (completed-initial) * (len(ids)-completed) / 60
            gpu_memory = f" | MPS driver {torch.mps.driver_allocated_memory()/1e9:.2f} GB" if DEVICE.type == "mps" else ""
            print(f"{completed:,}/{len(ids):,} | ETA {eta:.1f} min{gpu_memory}", flush=True)
            if completed >= next_check:
                next_check = completed + 40

predictions = pd.DataFrame((probabilities >= threshold).astype(np.int8), columns=LABELS).reindex(columns=columns[1:])
predictions.insert(0, "video_id", ids)
destination = folder / f"submission{suffix}.csv"
temporary = destination.with_suffix(".tmp")
predictions.to_csv(temporary, index=False)
verified = pd.read_csv(temporary, dtype={"video_id": str})
assert verified.shape == template.shape
assert verified.columns.tolist() == columns and verified["video_id"].tolist() == ids
assert verified[columns[1:]].isin([0, 1]).all().all()
temporary.replace(destination)
if arguments.output_copy is not None:
    arguments.output_copy.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_copy.write_bytes(destination.read_bytes())
    assert arguments.output_copy.read_bytes() == destination.read_bytes()
print(f"Saved and validated {destination} | {len(verified):,} rows | "
      f"no predicted errors: {(verified[columns[1:]].sum(axis=1) == 0).sum():,}", flush=True)
