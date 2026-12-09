# railFlaw-segmentation — bàn giao

Đã tạo dự án tại `D:\Code\railFlaw-segmentation` và dữ liệu YOLO-seg tại `D:\dataset\rail\yolo`.

- Đã chuyển đổi **11,520 cặp ảnh–mask**; con số này bao gồm cả hai phiên bản NRSD và 10 cặp Rail-5k tham khảo.
- Có **25,049 polygon**, **15 ảnh nền** có mặt nạ rỗng hợp lệ.
- Polygon/mask roundtrip IoU thấp nhất **99.99169274%**; trung bình **99.99999891%**.
- Cấu hình mặc định: **5,783 train / 511 val / 542 test**; val/test chỉ ảnh thật.
- Có **15 kiểm thử qua** và kiểm tra đủ **11,520 tệp nhãn**, không phát hiện lỗi nhãn/nhóm vượt split hoặc ảnh trùng hash vượt split.
- YOLO26n-seg đã chạy thử **1 epoch CPU với 8 train / 4 val**, lưu best.pt và last.pt. Đây là kiểm tra pipeline; **chưa chạy huấn luyện 100 epoch trên toàn bộ dữ liệu**.

## Bắt đầu

```powershell
cd D:\Code\railFlaw-segmentation
.\.venv\Scripts\python.exe train.py
```

Cấu hình huấn luyện: `configs/train.yaml`, mặc định `yolo26n-seg.pt`, 100 epoch, imgsz 640, batch 8, mask_ratio 1, workers 0, device auto.

Máy hiện tại: Intel Core i3-4130 / Intel HD Graphics 4400, PyTorch CPU, không có CUDA khả dụng. Có thể chuyển môi trường sang GPU để chạy huấn luyện đầy đủ nhanh hơn; các lệnh và cấu hình đã có trong README.

## Các lệnh chính

```powershell
.\.venv\Scripts\python.exe prepare.py
.\.venv\Scripts\python.exe validate.py
.\.venv\Scripts\python.exe train.py --smoke
.\.venv\Scripts\python.exe train.py --model yolo26s-seg.pt --epochs 100 --device 0
.\.venv\Scripts\python.exe evaluate.py --weights runs/yolo26n_rail_seg/weights/best.pt --split test
.\.venv\Scripts\python.exe preview.py
```

## Chọn dữ liệu

Lớp chung: `0: rail_surface_defect`. RSDDs, NRSD, NEU và CGAN có các mask theo encoding khác nhau, đã được giải mã riêng rồi chuyển sang polygon chuẩn hóa [0,1]. Các vùng liên thông được dùng làm instance dẫn xuất từ semantic mask.

Hai phiên bản NRSD đều được chuyển đổi, nhưng chỉ bản relabel có trong cấu hình tổng hợp. Crop của cùng ảnh gốc, ảnh trùng SHA-256, và ảnh CGAN với frame RSDDs nguồn được giữ cùng split. CGAN chỉ bổ sung phần train của cấu hình tổng hợp; đánh giá val/test dùng ảnh thật.

Mask Rail-5k sample khớp phép tô bounding box LW trong XML. Bản chuyển đổi 10 cặp được giữ riêng trong `yolo/Rail5k_sample`, **không nằm trong cấu hình train mặc định**. Nhiều nhãn Rail-5k không có ảnh nguồn nên không thể chuyển thành mẫu huấn luyện hoàn chỉnh.

Ảnh và nhãn gốc được giữ nguyên nội dung. Các bộ không có segmentation đã được chuyển nguyên thư mục sang `D:\dataset\rail_excluded_no_segmentation`; RESTORE_INFO.json lưu thông tin khôi phục. Không xóa dữ liệu gốc.

## Tệp cần xem

- `README.md`: hướng dẫn đầy đủ.
- `requirements-lock.txt`: phiên bản môi trường đã kiểm thử.
- `reports/project_verification.json`: kết quả xác minh.
- `reports/smoke_training.json`: kết quả chạy thử, không phải đánh giá chất lượng mô hình đầy đủ.
- `reports/dataset_preview.jpg`: ảnh xem trước nhãn.
- `D:\dataset\rail\yolo\manifest.csv`: ánh xạ ảnh–mask–nhãn YOLO, nhóm split, hash và chất lượng chuyển đổi.

Tài liệu: [YOLO26](https://docs.ultralytics.com/models/yolo26/), [định dạng segmentation](https://docs.ultralytics.com/datasets/segment/), [huấn luyện](https://docs.ultralytics.com/modes/train/).
