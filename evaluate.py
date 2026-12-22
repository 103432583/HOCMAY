"""Đo truy xuất ảnh Re-ID, với phép thử mô phỏng hoặc thư mục Market-1501."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from core import ROOT, embed, hsv_hog, load_model
from make_demo import render


def metrics(scores, query_ids, gallery_ids, query_cam, gallery_cam):
    averages, first_hits = [], []
    for row, pid, cam in zip(scores, query_ids, query_cam):
        order = np.argsort(-row, kind="stable")
        allowed = (gallery_ids[order] != -1) & ~(
            (gallery_ids[order] == pid) & (gallery_cam[order] == cam)
        )
        relevant = gallery_ids[order[allowed]] == pid
        positions = np.flatnonzero(relevant) + 1
        if positions.size:
            first_hits.append(positions[0])
            averages.append(float((np.arange(1, positions.size + 1) / positions).mean()))
    if not averages:
        raise ValueError("Tập kiểm thử không có truy vấn hợp lệ.")
    first_hits = np.array(first_hits)
    return {"queries": len(averages), "rank1": float((first_hits <= 1).mean()),
            "rank5": float((first_hits <= 5).mean()), "mAP": float(np.mean(averages))}


def synthetic():
    train = [(p, c, render(p, c, 3)) for p in range(12) for c in (0, 1)]
    query = [(p, 0, render(p, 0, 4)) for p in range(12, 28)]
    gallery = [(p, c, render(p, c, 5)) for p in range(12, 28) for c in (1, 2)]
    return train, query, gallery


def market(path):
    def samples(folder):
        rows = []
        for file in sorted((path / folder).glob("*.jpg")):
            pid, camera = file.stem.split("_")[:2]
            rows.append((int(pid), int(camera[1]), file))
        if not rows:
            raise ValueError(f"Không có JPG trong {path / folder}")
        return rows
    train = [row for row in samples("bounding_box_train") if row[0] > 0]
    return train, samples("query"), samples("bounding_box_test")


def read(source):
    if isinstance(source, Image.Image):
        return source
    with Image.open(source) as image:
        return image.convert("RGB")


def encode(rows, model=None):
    if model is None:
        return np.stack([hsv_hog(read(source)) for _, _, source in rows])
    batches = []
    for start in range(0, len(rows), 32):
        batches.append(embed(model, [read(source) for _, _, source in rows[start:start + 32]]))
    return np.concatenate(batches)


def train_svm(rows, seed=42):
    rng = np.random.default_rng(seed)
    groups = {}
    for row in rows:
        groups.setdefault(row[0], []).append(row)
    eligible = [pid for pid, group in groups.items() if len(group) >= 2]
    if len(eligible) < 2:
        raise ValueError("SVM cần ít nhất hai ID huấn luyện có từ hai ảnh.")
    features, labels = [], []
    for pid in eligible:
        group = groups[pid]
        others = [other for other in eligible if other != pid]
        for _ in range(4):
            a, b = rng.choice(len(group), 2, replace=False)
            other = groups[rng.choice(others)]
            first = hsv_hog(read(group[a][2]))
            features.append(np.abs(first - hsv_hog(read(group[b][2]))))
            features.append(np.abs(first - hsv_hog(read(other[rng.integers(len(other))][2]))))
            labels.extend([1, 0])
    return make_pipeline(StandardScaler(), LinearSVC(dual=False, max_iter=10000, random_state=seed)).fit(features, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", type=Path, help="Thư mục gốc Market-1501")
    parser.add_argument("--output", type=Path, default=ROOT / "ket_qua_demo.json")
    args = parser.parse_args()
    train, query, gallery = market(args.market) if args.market else synthetic()
    query_ids, query_cam = map(np.asarray, zip(*[(p, c) for p, c, _ in query]))
    gallery_ids, gallery_cam = map(np.asarray, zip(*[(p, c) for p, c, _ in gallery]))
    results = {"dataset": "Market-1501" if args.market else "Ảnh mô phỏng",
               "gallery": len(gallery), "models": {}}
    for name in ("osnet", "resnet", "svm"):
        model = load_model(name, ROOT / "weights" / f"{name}.pth") if name != "svm" else None
        svm = train_svm(train) if name == "svm" else None
        start = perf_counter()
        queries, candidates = encode(query, model), encode(gallery, model)
        encode_time = perf_counter() - start
        start = perf_counter()
        if svm is None:
            scores = queries @ candidates.T
        else:
            # Chấm theo lô nhỏ để giới hạn bộ nhớ khi gallery lớn.
            scores = np.stack([
                np.concatenate([svm.decision_function(np.abs(candidates[i:i+512] - q))
                                for i in range(0, len(candidates), 512)])
                for q in queries
            ])
        ranking_time = perf_counter() - start
        results["models"][name] = {
            **metrics(scores, query_ids, gallery_ids, query_cam, gallery_cam),
            "encode_seconds": round(encode_time, 4), "score_seconds": round(ranking_time, 4),
        }
        print(name, results["models"][name], flush=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
