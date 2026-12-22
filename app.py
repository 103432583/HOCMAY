"""Giao diện trình diễn tìm người theo ảnh trong video ghi sẵn."""
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import streamlit as st

from core import ROOT, load_model, rank_tracks, video_tracks

DATA = ROOT / "demo"
st.set_page_config(page_title="Tìm người trong video", page_icon="🔎", layout="wide")


@st.cache_resource
def osnet_model():
    return load_model("osnet", ROOT / "weights" / "osnet.pth")


def run_search(query, uploads, demo, frame_count):
    tracker_class = None
    if not demo:
        from ultralytics import YOLO
        tracker_class = YOLO
    results, sources = [], {}
    with TemporaryDirectory() as tmp:
        inputs = [(p.name, p.read_bytes()) for p in sorted(DATA.glob("*.mp4"))] if demo else uploads
        for index, (name, payload) in enumerate(inputs):
            with st.spinner(f"Đang xử lý {name}…"):
                sources[index] = payload
                path = Path(tmp) / f"{index}.mp4"
                path.write_bytes(payload)
                if demo:
                    annotation_path = DATA / Path(name).with_suffix(".json")
                    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
                    tracks = video_tracks(path, annotations=annotations)
                else:
                    detector = tracker_class(str(ROOT / "weights" / "yolov8n.pt"))
                    tracks = video_tracks(path, detector=detector)
                for row in rank_tracks(osnet_model(), query, tracks, frame_count):
                    results.append({**row, "source": index, "video": name})
    return sorted(results, key=lambda row: row["score"], reverse=True), sources


search_tab, eval_tab = st.tabs(["Tìm kiếm", "Đánh giá"])
with search_tab:
    st.title("Tìm người trong video")
    st.write("Đối chiếu ảnh toàn thân với các đoạn xuất hiện trong video bằng OSNet.")
    controls, output = st.columns([1, 2], gap="large")
    with controls:
        mode = st.radio("Nguồn dữ liệu", ["Demo mô phỏng", "Tải lên video"], horizontal=True)
        demo = mode == "Demo mô phỏng"
        if demo:
            scenario = st.selectbox("Kịch bản", ["Có người cần tìm", "Người cần tìm vắng mặt"])
            filename = "muc_tieu.png" if scenario == "Có người cần tìm" else "vang_mat.png"
            image_bytes = (DATA / filename).read_bytes()
            files = []
            st.caption("Demo dùng khung bao và ID đã gán nhãn. Ngưỡng 0,80 minh họa trên dữ liệu này.")
        else:
            query_file = st.file_uploader("Ảnh toàn thân đã cắt của một người", type=["png", "jpg", "jpeg"])
            files = st.file_uploader("Video MP4", type=["mp4"], accept_multiple_files=True)
            image_bytes = query_file.getvalue() if query_file else None

        image = None
        if image_bytes:
            try:
                with Image.open(BytesIO(image_bytes)) as opened:
                    image = opened.convert("RGB")
                st.image(image, width=124, caption="Ảnh truy vấn")
            except (OSError, ValueError, Image.DecompressionBombError):
                st.error("Ảnh không đọc được. Hãy chọn tệp JPG hoặc PNG hợp lệ.")

        frames = st.radio("Số ảnh dùng để đại diện một đoạn", [1, 4], index=1, horizontal=True)
        search_key = (mode, image_bytes, frames, tuple((f.name, f.file_id) for f in files))
        can_run = image is not None and (demo or bool(files))
        if st.button("Tìm trong video", type="primary", disabled=not can_run):
            st.session_state.pop("result", None)
            try:
                uploads = [(file.name, file.getvalue()) for file in files]
                results, sources = run_search(image, uploads, demo, frames)
                st.session_state.result = search_key, results, sources
            except Exception as exc:
                st.error(f"Xử lý thất bại. {exc}")

    with output:
        st.subheader("Kết quả tìm kiếm")
        stored = st.session_state.get("result")
        if stored and stored[0] == search_key:
            _, rows, sources = stored
            threshold = st.slider("Điểm cosine tối thiểu", -1.0, 1.0, .80 if demo else -1.0, .01,
                                  help="Điểm tương đồng ngoại hình. Ngưỡng cần hiệu chỉnh theo dữ liệu.")
            eligible = [row for row in rows if row["score"] >= threshold]
            st.caption(f"{len(eligible)} / {len(rows)} đoạn đạt ngưỡng. Hãy xem lại video để xác nhận.")
            if not eligible:
                st.info("Không có đoạn nào đạt ngưỡng.")
            else:
                labels = [
                    f"{i + 1}. {row['video']} · đoạn {row['id']} · {row['time']:.2f}s · {row['score']:.3f}"
                    for i, row in enumerate(eligible)
                ]
                selected = st.selectbox("Chọn đoạn để đối chiếu", range(len(eligible)),
                                        format_func=labels.__getitem__)
                row = eligible[selected]
                left, right = st.columns([1, 3])
                with left:
                    st.image(row["image"], width=108, caption="Ứng viên")
                    st.metric("Cosine", f"{row['score']:.3f}")
                with right:
                    st.video(sources[row["source"]], start_time=int(row["time"]))
                    st.caption(f"Khoảng xuất hiện {row['start']:.2f}–{row['end']:.2f} giây")
                st.dataframe([
                    {"Hạng": i + 1, "Video": row["video"], "Đoạn": row["id"],
                     "Giây": round(row["time"], 2), "Cosine": round(row["score"], 4)}
                    for i, row in enumerate(eligible)
                ], hide_index=True)
        else:
            st.info("Chọn ảnh và nguồn video, sau đó bấm Tìm trong video.")

with eval_tab:
    st.title("So sánh mô hình Re-ID")
    report = json.loads((ROOT / "ket_qua_demo.json").read_text(encoding="utf-8"))
    st.caption("Thử nghiệm trên ảnh mô phỏng có nhãn. Mỗi mô hình dùng cùng truy vấn và tập ứng viên.")
    names = {"osnet": "OSNet x1.0", "resnet": "ResNet-50 Re-ID", "svm": "HOG + HSV + SVM"}
    st.dataframe([
        {"Mô hình": names[name], "Truy vấn": row["queries"], "Rank-1": f"{row['rank1']:.1%}",
         "Rank-5": f"{row['rank5']:.1%}", "mAP": f"{row['mAP']:.1%}",
         "Trích đặc trưng (s)": row["encode_seconds"], "Chấm điểm (s)": row["score_seconds"]}
        for name, row in report["models"].items()
    ], hide_index=True)
    st.markdown(
        "**Rank-1 / Rank-5** đo tỷ lệ truy vấn có ít nhất một ảnh đúng trong 1 / 5 kết quả đầu. "
        "**mAP** lấy trung bình AP của từng truy vấn, xét vị trí của tất cả ảnh đúng."
    )
