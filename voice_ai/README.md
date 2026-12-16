# AI Điều Khiển Xe Tránh Vật Cản Bằng Giọng Nói (Micro Điện Thoại)

## 1. Cấu trúc thư mục

```text
xe_do_line/voice_ai/
├── features.py       # Trích 99 đặc trưng âm thanh (MFCC + Delta + Spectral)
├── embeddings.py     # Đặc trưng từ model nhúng giọng nói đã huấn luyện sẵn (ONNX, tự tải ~2.4 MB)
├── train_voice.py    # Huấn luyện, so sánh MFCC vs model nhúng, kiểm tra cả trên mẫu bị méo
├── nlp_voice.py      # Phân tích câu tiếng Việt tự nhiên (Web Speech API)
├── voice_server.py   # Máy chủ HTTPS FastAPI phục vụ web điện thoại & gửi lệnh ESP32
├── navigation.py     # A* tìm đường ngắn nhất, đổi nét vẽ → lệnh, bộ chạy lộ trình
├── asr_whisper.py    # (Tùy chọn) nhận diện cả câu bằng Whisper có sẵn, offline
├── tests/            # pytest: python -m pytest voice_ai/tests
└── static/
    ├── index.html      # Điện thoại: Điều khiển AI + Thu âm & Train
    ├── dashboard.html  # /dashboard: siêu âm, trạng thái, biểu đồ, nhật ký lệnh
    ├── map.html        # /map: tìm đường ngắn nhất trên lưới + vẽ đường đi
    └── camera.html     # /camera: camera điện thoại nhận diện vật thể
```

## 2. Cách chạy từ đầu đến cuối

1. **Nạp lại [xe_do_line/main.py](../main.py)** lên ESP32 qua Thonny (đã thêm hỗ trợ thời gian chạy lệnh giọng nói `&t=...` và `/ping`). Chạy xe và xem địa chỉ IP in trong Shell (ví dụ `192.168.1.50`).
2. **Chạy Voice AI Server trên Laptop** (cùng mạng Wi-Fi với điện thoại và ESP32):
   ```powershell
   python d:\ThucTap\Car\xe_do_line\voice_ai\voice_server.py
   ```
   Terminal sẽ in ra link **`https://<IP_LAPTOP>:8443`**.
3. **Mở link trên điện thoại** (Chrome Android hoặc Safari iPhone):
   - Vì dùng chứng chỉ HTTPS tự ký (để trình duyệt cho phép bật Micro), lần đầu bấm **Nâng cao (Advanced) → Tiếp tục truy cập (Proceed)** và bấm **Cho phép Micro**.
   - Nhập **IP của ESP32** vào ô trên cùng rồi bấm **Kết nối xe**.
4. **Thu âm & Train mô hình AI của chính bạn** (Tab **Thu âm & Train AI**):
   - Chọn từng nhãn (`Tiến`, `Lùi`, `Trái`, `Phải`, `Dừng`, `Né vật`, `Nhiễu nền`), bấm nút thu **15–20 mẫu/nhãn**.
   - Bấm **Huấn luyện Mô hình AI ngay** — server tự chia cross-validation không rò rỉ dữ liệu, so sánh với Baseline và nạp model tốt nhất.
5. **Điều khiển xe bằng giọng nói** (Tab **Điều khiển Giọng nói**):
   - Nhấn giữ **`🎙️ NHẤN GIỮ ĐỂ NÓI (AI Tự Train)`** rồi nói từ khóa → AI nhận diện và gửi lệnh xuống xe.
   - Hoặc bấm **`🗣️ Nói câu dài (Web Speech)`** để nói cả câu như *"tiến 3 giây"*, *"quay trái"*, *"tránh vật cản"*.

## 3. Dashboard, bản đồ và tự lái

**Nạp lại `main.py` lên ESP32** (đã thêm endpoint `/status`), rồi chạy server như trên. Server in thêm 2 link:

- `/dashboard`: khoảng cách 3 siêu âm theo thời gian thực, chế độ/lệnh/tốc độ, tiến độ lộ trình, kết quả nhận diện giọng nói, nhật ký lệnh; có nút Dừng, Tự tránh, Lái tay, chỉnh tốc độ.
- `/map`:
  - **Tìm đường ngắn nhất**: vẽ vật cản trên lưới, đặt điểm xuất phát (chọn hướng xe) và đích → *Tìm đường* xem trước → *Chạy*. Thuật toán A* có phạt khi rẽ (ít quay hơn) và vùng an toàn quanh vật cản (0–2 ô).
  - **Vẽ đường đi**: vẽ một nét liền, điểm đặt bút đầu là chỗ xuất phát; nét vẽ được làm gọn thành các đoạn thẳng + góc quay rồi xe chạy theo.

### Hiệu chỉnh (rất quan trọng)
Xe **không có encoder/la bàn**, nên mọi lộ trình chạy theo *thời gian* (vòng hở). Trong khung *Hiệu chỉnh xe*:
1. Bấm *Chạy thử 2 giây*, đo quãng đường thực, nhập vào *Đo được* → *Tính* → *Lưu*.
2. Bấm *Quay thử 90°*, nhập góc thực xe quay được → *Tính* → *Lưu*.

Sai số sẽ tích lũy trên lộ trình dài (trượt bánh, pin yếu, đổi tốc độ), nên hiệu chỉnh lại khi thay pin hoặc đổi mặt sàn. Siêu âm phía trước vẫn dừng xe khi có vật cản dưới 22 cm. Muốn đi chính xác hơn cần thêm encoder bánh xe hoặc cảm biến góc (MPU6050).

### Nhận diện giọng nói
- Nút **Nhấn giữ để nói (AI tự train)**: model của bạn, nhận từ khóa Tiến/Lùi/Trái/Phải/Dừng/Né.
- Nút **Whisper**: model nhận diện tiếng nói có sẵn, hiểu cả câu như "quay trái 2 giây". Cài thêm `pip install faster-whisper` (lần đầu tự tải model, cần Internet; đặt `WHISPER_MODEL=base` nếu máy yếu).
- Mẹo cho model tự train: thu thêm mẫu **Nhiễu nền** (hiện chỉ có 3 mẫu) và thu ở nhiều giọng/khoảng cách.

## 4. Camera nhận diện vật thể

Mở `https://<IP_LAPTOP>:8443/camera` **trên điện thoại** → *Bật camera* (cho phép truy cập camera). Model **COCO-SSD** (TensorFlow.js) chạy ngay trên điện thoại, nhận diện **80 loại vật thể** (người, ô tô, xe máy, chó, mèo, chai, ghế, laptop, điện thoại...), vẽ khung kèm **tên tiếng Việt** và độ tin cậy, ghi nhật ký vật thể mới xuất hiện, có tùy chọn đọc tên bằng giọng nói. Dashboard hiển thị vật thể đang thấy.

- Lần đầu chạy server sẽ tự tải thư viện + model (~32 MB, cần Internet) vào `static/vendor/` (không commit lên git). Có thể tải trước bằng `python voice_ai/vision_assets.py`. Sau đó điện thoại không cần Internet.
- Nút *Đổi camera* chuyển camera sau/trước; thanh trượt chỉnh độ tin cậy tối thiểu.
- Model COCO chỉ biết 80 loại có sẵn. Với **đồ vật riêng của bạn**, dùng khung **🧠 Dạy vật mới** ngay trên trang camera:
  1. Bật camera, hướng vào vật, gõ tên (vd "Cốc của tôi"), **giữ** nút *📸 Giữ để chụp* và xoay vật/đổi góc (~30 mẫu/vật).
  2. Dạy thêm nhãn **"Nền"** (camera không thấy vật nào) và ít nhất 1 vật nữa. Cần ≥ 2 nhãn mới nhận diện.
  3. Học xong ngay trên điện thoại (đặc trưng MobileNet v2 + KNN, không cần GPU). Dữ liệu lưu ở `voice_ai/custom_objects.json` nên không mất khi tải lại trang. Vật đã dạy hiện thành thẻ tím 🧠 cùng độ tin cậy.
  - Mẹo: chụp ở đúng nơi/ánh sáng sẽ dùng; mỗi vật nên có mẫu từ nhiều khoảng cách. Phương pháp này nhận diện **cả khung hình** (không vẽ khung quanh vật); muốn khoanh vùng riêng cần train YOLO trên máy có GPU.

### Xem camera trực tiếp trên Dashboard
Trên trang `/camera` (điện thoại) giữ bật ô **📡 Phát lên Dashboard**. Điện thoại ghép khung hình + khung nhận diện thành ảnh JPEG (640 px, tối đa 30 khung/giây; mạng nghẽn thì tự giảm cỡ ảnh để giữ độ mượt) gửi lên server; trang `/dashboard` (laptop) hiện **● LIVE** và phát lại dạng MJPEG. Bấm vào ảnh để xem toàn màn hình. Tắt ô phát hoặc tắt camera thì Dashboard báo "Chưa có tín hiệu" sau ~3 giây.
- Tốc độ thực tế phụ thuộc điện thoại và Wi-Fi. Nếu giật, thử giảm số vật thể trong khung hình hoặc đứng gần router hơn.
- Ảnh chỉ đi trong mạng nội bộ qua server của bạn, không gửi ra Internet, và không được lưu ra đĩa.

## 5. Train giọng nói chính xác hơn (Tiến / Lùi / Trái / Phải / Dừng / Né)

Nút **Huấn luyện mô hình AI ngay** giờ dùng **model nhúng giọng nói đã huấn luyện sẵn** (mel-spectrogram + embedding 96 chiều, ONNX, từ dự án openWakeWord) rồi chỉ train phần phân loại trên giọng của bạn. Lần đầu server tự tải 2 file (~2.4 MB) vào `voice_ai/models/` (cần Internet và `pip install onnxruntime`); nếu không tải được sẽ quay về MFCC như cũ.

- Mỗi mẫu được nhân thêm (nói nhanh/chậm, có ồn, nói nhỏ) **chỉ trong lúc train**; điểm kiểm tra tách theo mẫu gốc nên không rò dữ liệu.
- Báo cáo có 2 điểm: **sạch** (như lúc thu) và **méo** (nói nhanh/chậm, ồn, nhỏ). Mô hình tốt nhất được chọn theo trung bình hai điểm, nên ít "ảo" hơn.
- Nếu có ít hơn 20 mẫu *Nhiễu nền*, hệ thống tự thêm nhiễu tổng hợp để xe biết từ chối âm thanh không phải lệnh. Vẫn nên thu nhiễu thật (tiếng quạt, tiếng xe chạy, tiếng nói chuyện).
- Kết quả đo trên bộ dữ liệu mẫu 95 clip: MFCC cũ đạt ~83% khi âm thanh bị méo và nhầm trái↔phải 9/120 lượt; model nhúng đạt ~96% và 0 lượt nhầm. Đây là thử nghiệm cùng một người nói; ngoài đời cần thu thêm giọng/khoảng cách khác nhau.
- Chạy bằng dòng lệnh: `python voice_ai/train_voice.py`.
