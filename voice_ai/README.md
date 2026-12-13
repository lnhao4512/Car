# AI Điều Khiển Xe Tránh Vật Cản Bằng Giọng Nói (Micro Điện Thoại)

## 1. Cấu trúc thư mục

```text
xe_do_line/voice_ai/
├── features.py       # Trích 99 đặc trưng âm thanh (MFCC + Delta + Spectral)
├── train_voice.py    # Huấn luyện & so sánh Baseline, RandomForest, SVM, MLP
├── nlp_voice.py      # Phân tích câu tiếng Việt tự nhiên (Web Speech API)
├── voice_server.py   # Máy chủ HTTPS FastAPI phục vụ web điện thoại & gửi lệnh ESP32
└── static/index.html # Giao diện điện thoại: Điều khiển AI + Thu âm & Train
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
