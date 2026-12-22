# Tìm người mất dấu trong video bằng OSNet

Ứng dụng chạy cục bộ. Đầu vào là một ảnh toàn thân đã cắt của người cần tìm và video MP4. Đầu ra là các đoạn xuất hiện được xếp theo điểm tương đồng, kèm ảnh đối chiếu, tên video và mốc thời gian để mở lại.

## Chạy trên Windows

1. Giải nén toàn bộ tệp ZIP. Cài Python 3.12 bản 64-bit và bật tùy chọn thêm Python vào PATH khi cài.
2. Mở thư mục giải nén rồi bấm đúp **Chay_Windows.bat**. Lần đầu cần mạng để cài thư viện. Ba tệp trọng số và hai video demo đã có sẵn.
3. Trình duyệt sẽ mở ở http://127.0.0.1:8501. Giữ cửa sổ lệnh mở khi trình diễn. Sau khi cài thành công, có thể chạy demo offline.
4. Để dừng, nhấn Ctrl+C trong cửa sổ lệnh. Nếu cần đổi cổng, chạy thủ công và thêm `--server.port 8502`.

Nếu chạy thủ công trong PowerShell tại thư mục giải nén:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

## Kịch bản trình bày

1. Chọn **Demo mô phỏng**, **Có người cần tìm**, **4 ảnh**, rồi bấm **Tìm trong video**. Mục tiêu là nhân vật ID 12, xuất hiện trong cả hai video. Chọn lần lượt các ứng viên đầu và chỉ ra mốc thời gian.
2. Chạy lại với **1 ảnh**. Cả hai lần đều dùng cùng ảnh truy vấn, cùng các đoạn và cùng trọng số. Quan sát điểm và thứ hạng thay đổi. Kịch bản ngắn này minh họa thao tác, cần nhiều video để kết luận lợi ích của việc gộp ảnh.
3. Chọn **Người cần tìm vắng mặt**. Ở ngưỡng minh họa 0,80, giao diện báo không có đoạn đạt ngưỡng. Hạ về -1 để xem ứng viên có ngoại hình gần nhất dù mục tiêu vắng mặt. Trong thí nghiệm thực tế, chọn ngưỡng trước trên tập xác thực có cả truy vấn có mặt và vắng mặt.
4. Mở tab **Đánh giá**, giải thích Rank-1, Rank-5 và mAP. Các con số hiển thị được tính bằng mã trong gói và sử dụng dữ liệu mô phỏng.
5. Để trình diễn phát hiện và theo dõi tự động, chuyển sang **Tải lên video**. Dùng một ảnh đã cắt và một clip MP4 ngắn có người tham gia đồng ý. Nên dùng video H.264 để phát ổn định trong trình duyệt. Nhánh này chạy YOLOv8n và ByteTrack trên CPU nên có thể chậm với video dài.

Demo đóng gói dùng khung bao và ID gán nhãn để kiểm tra riêng tầng Re-ID. Nhánh tải lên phân tích khung hình bằng YOLOv8n và duy trì ID qua ByteTrack trong từng tệp. ID theo dõi có phạm vi theo video. Độ tương đồng OSNet là điểm xếp hạng ngoại hình, có thể nhầm người mặc đồ giống nhau hoặc bỏ sót khi ảnh quá mờ, che khuất hay đổi trang phục.

## Đọc code để bảo vệ

| Vị trí | Dữ liệu và cách xử lý |
|---|---|
| `app.py → run_search` | Mở ảnh và video, chọn nguồn khung bao theo chế độ, gọi hàm xếp hạng, rồi ánh xạ kết quả về video để xem. |
| `core.py → video_tracks` | Từ khung hình lấy hộp và ID, cắt ảnh, tính thời điểm bằng chỉ số khung hình chia FPS, gom các ảnh vào cùng ID. |
| `core.py → PREPROCESS, embed` | Mỗi ảnh RGB thành tensor [3, 256, 128]. Ghép lô thành [B, 3, 256, 128]. OSNet xuất [B, 512], sau đó chuẩn hóa L2 trên chiều đặc trưng. |
| `osnet.py → OSBlock.forward` | Nén số kênh, đưa tensor qua bốn nhánh có số lớp tích chập khác nhau, dùng cùng một cổng cho bốn đầu ra, cộng các nhánh, chiếu kênh và cộng đường tắt. |
| `osnet.py → ChannelGate.forward` | Average pooling theo không gian, hai phép chiếu 1×1 và sigmoid tạo hệ số theo từng kênh. Nhân hệ số với tensor của nhánh để mô hình điều tiết cường độ đặc trưng. |
| `core.py → rank_tracks` | Một ảnh dùng khung giữa. Chế độ bốn ảnh lấy tối đa bốn mốc rải đều. Tính trung bình embedding, chuẩn hóa lại, nhân vô hướng với embedding truy vấn đã chuẩn hóa để ra cosine. Ảnh minh họa là ảnh có điểm riêng cao nhất trong số ảnh đã lấy. |
| `evaluate.py → train_svm` | Tạo cặp ảnh cùng/khác danh tính từ tập train. HOG mã hóa hướng gradient, HSV mã hóa phân bố màu theo bốn vùng xếp từ trên xuống dưới. SVM tuyến tính nhận hiệu tuyệt đối của hai vectơ, dùng điểm quyết định để xếp hạng. |
| `evaluate.py → metrics` | Sắp điểm giảm dần, loại ảnh rác và ảnh cùng ID cùng camera. Với từng truy vấn có kết quả đúng, tính AP là trung bình precision tại những hạng chứa ảnh đúng. |

Ví dụ, nếu hai ảnh đúng nằm hạng 1 và 3 thì Rank-1 của truy vấn đó bằng 1, còn AP bằng (1/1 + 2/3)/2 = 0,8333. Ở chế độ bốn ảnh, việc chuẩn hóa lại sau khi lấy trung bình giúp tích vô hướng vẫn là cosine.

### Huấn luyện và suy luận

Khi huấn luyện Re-ID theo nhãn, đầu phân loại dự đoán ID trong tập train và sai số phân loại dùng để cập nhật bộ trích đặc trưng. Khi suy luận, ứng dụng lấy embedding trước đầu phân loại để so sánh hai ảnh, kể cả khi người trong ảnh chưa có trong dữ liệu huấn luyện. Bản trình diễn dùng trọng số Re-ID đã huấn luyện của OSNet và ResNet-50. SVM được fit khi chạy đánh giá. So sánh này phản ánh các phiên bản mô hình và quy trình huấn luyện đã chọn.

## Chạy lại thực nghiệm

Sau khi cài thư viện, từ thư mục dự án:

```powershell
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe evaluate.py --market "D:\Datasets\Market-1501-v15.09.15" --output ket_qua_market.json
```

Lệnh đầu tái lập `ket_qua_demo.json`. Ảnh mô phỏng có 12 ID cho huấn luyện SVM, 16 ID kiểm thử, 16 truy vấn và 32 ảnh ứng viên. Tách theo ID. Hai mô hình sâu dùng trọng số MSMT17, không tinh chỉnh trên ảnh mô phỏng. Thời gian trích bao gồm đọc và tiền xử lý ảnh, không gồm tải mô hình hay fit SVM. Lệnh thứ hai cần bộ ảnh Market-1501 đã giải nén có `bounding_box_train`, `query`, `bounding_box_test`. Bộ ảnh này không đóng gói. Khi đánh giá dữ liệu thực, báo cáo giao thức, số truy vấn hợp lệ, phần cứng, Rank-1, Rank-5, mAP, và tỷ lệ báo nhầm tại ngưỡng đã chọn trước trên tập xác thực riêng.

Để sinh lại video mô phỏng từ mã, cài FFmpeg có libx264 rồi chạy `python make_demo.py`. Dữ liệu demo đã có sẵn nên FFmpeg không cần thiết cho việc chạy app.

## Nguồn mô hình

- [Zhou và cộng sự, Omni-Scale Feature Learning for Person Re-Identification, ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/html/Zhou_Omni-Scale_Feature_Learning_for_Person_Re-Identification_ICCV_2019_paper.html).
- [Mã OSNet từ Torchreid](https://github.com/KaiyangZhou/deep-person-reid/blob/master/torchreid/models/osnet.py), giữ giấy phép trong `OSNet-LICENSE`. [Checkpoint OSNet x1.0 MSMT17 từ tác giả](https://huggingface.co/kaiyangzhou/osnet).
- [Checkpoint ResNet-50 MSMT17 từ Torchreid Model Zoo](https://github.com/KaiyangZhou/deep-person-reid/blob/master/docs/MODEL_ZOO.md). Trọng số hai backbone đã được đóng gói lại FP16 để giảm dung lượng. Khi nạp, mô hình suy luận CPU bằng FP32.
- [Trọng số YOLOv8n từ Ultralytics](https://github.com/ultralytics/assets/releases/tag/v8.3.0), dùng với [Ultralytics YOLO và ByteTrack](https://github.com/ultralytics/ultralytics) theo điều khoản giấy phép upstream.

## Kiểm tra trước khi bàn giao

- Đã chạy tương tác giao diện tự động với cả hai kịch bản, chế độ 1/4 ảnh, lọc ngưỡng và chuyển sang chế độ tải video.
- Với demo có mục tiêu, hai kết quả đầu là ID 12 từ hai camera. Với demo vắng mục tiêu, ngưỡng minh họa 0,80 loại tất cả ứng viên.
- Đã kiểm tra luồng YOLOv8n → ByteTrack → OSNet bằng một clip ngắn tạo từ ảnh ví dụ của Ultralytics. Pipeline tạo được bốn đoạn theo dõi và xếp người được trích làm truy vấn lên đầu. Đây là phép thử tích hợp với ảnh tham chiếu lấy từ chính clip.
- Kết quả đo trong gói dùng ảnh mô phỏng. Market-1501 và video quay thực địa cần được chạy riêng để có số liệu báo cáo cho các nguồn đó. Giao diện và pipeline đã chạy trên Linux CPU. Tệp khởi chạy PowerShell/batch dành cho máy Windows có Python đã cài.
