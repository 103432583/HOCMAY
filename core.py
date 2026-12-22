"""Trích đặc trưng, gom ảnh theo track và xếp hạng ứng viên."""
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from torchvision.models import resnet50

from osnet import osnet_x1_0

ROOT = Path(__file__).resolve().parent
PREPROCESS = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
])


def load_model(name, checkpoint):
    """Chỉ nhận tensor từ tệp checkpoint. Kiểm tra toàn bộ phần trích đặc trưng."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    if name == "osnet":
        model = osnet_x1_0(pretrained=False)
        head = "classifier."
    elif name == "resnet":
        model = resnet50(weights=None)
        model.fc = torch.nn.Identity()
        head = "fc."
    else:
        raise ValueError(f"Mô hình không hỗ trợ  {name}")
    backbone = {key: value for key, value in state.items() if not key.startswith(head)}
    result = model.load_state_dict(backbone, strict=False)
    missing = [key for key in result.missing_keys if not key.startswith(head)]
    if missing or result.unexpected_keys:
        raise ValueError(f"Checkpoint không khớp. Thiếu {missing}. Thừa {result.unexpected_keys}.")
    return model.eval()


@torch.inference_mode()
def embed(model, images):
    batch = torch.stack([PREPROCESS(image.convert("RGB")) for image in images])
    vectors = model(batch)
    return torch.nn.functional.normalize(vectors, dim=1).cpu().numpy()


def unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def hsv_hog(image):
    rgb = np.asarray(image.convert("RGB").resize((64, 128)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hog = cv2.HOGDescriptor((64, 128), (16, 16), (8, 8), (8, 8), 9)
    shape = unit(hog.compute(gray).ravel())
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    colors = []
    for stripe in np.array_split(hsv, 4):
        hist = cv2.calcHist([stripe.copy()], [0, 1], None, [12, 4], [0, 180, 0, 256])
        colors.append(unit(hist.ravel()))
    return np.concatenate([shape, *colors])


def rank_tracks(model, query, tracks, frames_per_track=4):
    query_vector = embed(model, [query])[0]
    results = []
    for track in tracks:
        samples = track["samples"]
        indices = np.linspace(0, len(samples) - 1, min(len(samples), frames_per_track), dtype=int)
        if frames_per_track == 1:
            indices = [len(samples) // 2]
        chosen = [samples[index] for index in indices]
        vectors = embed(model, [image for _, image in chosen])
        score = float(unit(vectors.mean(axis=0)) @ query_vector)
        best = int(np.argmax(vectors @ query_vector))
        results.append({
            "id": track["id"], "start": track["start"], "end": track["end"],
            "score": score, "time": chosen[best][0], "image": chosen[best][1],
        })
    return sorted(results, key=lambda row: row["score"], reverse=True)


def video_tracks(path, detector=None, annotations=None, sample_seconds=.35):
    """Một video độc lập. Demo dùng hộp và ID gán nhãn để kiểm tra Re-ID."""
    if (detector is None) == (annotations is None):
        raise ValueError("Cần đúng một nguồn cung cấp khung bao và ID theo dõi.")
    video = cv2.VideoCapture(str(path))
    tracks = defaultdict(list)
    end_times = {}
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not video.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Không mở được video {Path(path).name}")
        index = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if annotations is not None:
                boxes = annotations.get(str(index), [])
            else:
                pred = detector.track(frame, persist=True, classes=[0], conf=.1,
                                      tracker="bytetrack.yaml", verbose=False)[0].boxes
                boxes = [] if pred is None or pred.id is None else zip(
                    pred.id.int().cpu().tolist(), pred.xyxy.int().cpu().tolist()
                )
            stamp = index / fps
            for track_id, (x1, y1, x2, y2) in boxes:
                crop = frame[max(y1, 0):y2, max(x1, 0):x2]
                if crop.size == 0 or x2 <= 0 or y2 <= 0:
                    continue
                end_times[track_id] = stamp
                samples = tracks[track_id]
                if not samples or stamp - samples[-1][0] >= sample_seconds:
                    image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    image.thumbnail((128, 256))
                    samples.append((stamp, image))
            index += 1
        if index == 0:
            raise ValueError("Video không chứa khung hình đọc được.")
    finally:
        video.release()
    return [
        {"id": track_id, "start": samples[0][0], "end": end_times[track_id], "samples": samples}
        for track_id, samples in tracks.items()
    ]
