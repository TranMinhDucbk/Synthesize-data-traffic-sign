# Synthesize data – Vietnamese traffic signs (YOLO)

Duc Tran

Sinh dữ liệu tổng hợp để train YOLO (mọi phiên bản) phát hiện biển báo giao thông Việt Nam:
dán ảnh biển báo đã tách nền lên ảnh/video đường phố và tự tạo nhãn YOLO + `data.yaml`.

## Cấu trúc thư mục

```
Synthesize-data-traffic-sign/
├── background/          # Ảnh nền (.jpg/.png) — hoặc video (.mp4/.avi) cho generatevideo.py
├── sign/                # Mỗi folder con = 1 class, chứa ảnh biển (nên là PNG nền trong suốt)
│   ├── 101 - duong_cam/
│   └── ...
├── classes.txt          # Tự tạo lần đầu chạy — cố định ID class, đừng xóa sau khi đã train
├── synth_utils.py       # Hàm dùng chung
├── generatepicture.py   # Sinh ảnh + nhãn
└── generatevideo.py     # Sinh video + (tùy chọn) ảnh + nhãn từ video
```

Ảnh biển nên chụp/lấy ở nhiều góc. Ảnh không có kênh trong suốt (JPG) được tự xóa phần nền trắng
nối với mép ảnh; phần trắng bên trong biển được giữ nguyên.

## Cài đặt

```bash
pip install -r requirements.txt
```

## Sinh ảnh

```bash
python generatepicture.py                          # menu chọn chế độ
python generatepicture.py --mode trainval          # train + val (mặc định 10000 ảnh, 80/20)
python generatepicture.py --mode test              # test (10% số ảnh)
python generatepicture.py --mode trainval --num 2000 --seed 42 --out my_dataset
```

Các tham số khác (tỉ lệ class ưu tiên, kích thước biển, augmentation, mức chồng lấn tối đa...)
chỉnh ở đầu file `generatepicture.py`.

Augmentation: sáng/tối, tương phản, xoay, méo phối cảnh, làm mờ (Gaussian/motion) sau khi resize,
khớp độ sáng với nền, nhiễu, nén JPEG ngẫu nhiên. Các biển không che nhau quá `MAX_OVERLAP`.
Bounding box được tính sát theo phần biển thực sự hiển thị.

## Sinh từ video

Đặt video vào `background/` rồi chạy:

```bash
python generatevideo.py              # video kết quả + ảnh có nhãn trong dataset_from_video/
python generatevideo.py --no-dataset # chỉ xuất video
```

## Train

```bash
yolo detect train data=dataset_final_clean_priority/data.yaml model=yolo11n.pt imgsz=640
```

## Lưu ý

- Thêm class mới: chỉ cần tạo folder trong `sign/`, class mới được thêm vào CUỐI `classes.txt`
  nên ID các class cũ không đổi.
- Train/val/test sinh ra dùng chung ảnh nền và ảnh biển, nên mAP trên đó sẽ cao hơn thực tế.
  Hãy đánh giá cuối cùng trên ảnh đường phố thật có gán nhãn.
- Nên trộn thêm ảnh thật vào tập train để giảm khác biệt giữa ảnh tổng hợp và ảnh thật.
