# Mask Wearing Detection – YOLO26n

Prototype phát hiện tình trạng đeo khẩu trang trong ảnh bằng checkpoint YOLO26n đã huấn luyện.

## 1. Cấu trúc thư mục

```text
Mask_Detection_Prototype_Deploy/
├── app.py
├── requirements.txt
├── README.md
└── models/
    └── best.pt
```

**Quan trọng:** Copy file `best.pt` của thí nghiệm Baseline `imgsz=640` vào `models/best.pt`.
Không dùng file `yolo26n.pt` pretrained ban đầu thay cho `best.pt`.

## 2. Chạy thử trên máy tính

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Cài dependencies và chạy:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Mở địa chỉ local do Streamlit hiển thị, thường là `http://localhost:8501`.

## 3. Deploy công khai bằng Streamlit Community Cloud

1. Tạo repository mới trên GitHub, đặt tên ví dụ `mask-wearing-detection`.
2. Đặt repository ở chế độ **Public** để giảng viên có thể mở ứng dụng không cần được mời.
3. Upload `app.py`, `requirements.txt`, `README.md` và thư mục `models/best.pt`.
4. Vào https://share.streamlit.io/ và đăng nhập bằng GitHub.
5. Chọn **Create app** → **Yup, I have an app**.
6. Chọn repository vừa tạo, branch `main`, file chính `app.py`.
7. Trong **Advanced settings**, chọn Python 3.12.
8. Chọn **Deploy**. Sau khi deploy thành công, Streamlit tạo URL dạng:
   `https://ten-ung-dung.streamlit.app`
9. Mở URL bằng cửa sổ ẩn danh hoặc trình duyệt khác để kiểm tra quyền truy cập, sau đó gửi URL cho giảng viên.

## 4. Lưu ý về checkpoint

- Checkpoint `best.pt` là file cần thiết để chạy ứng dụng.
- Nếu file nhỏ hơn 25 MiB, có thể upload trực tiếp qua giao diện GitHub trên trình duyệt.
- GitHub giới hạn upload qua trình duyệt ở 25 MiB; file trên 50 MiB có cảnh báo khi push bằng Git và trên 100 MiB bị chặn trong Git thông thường. Khi đó cần dùng Git LFS hoặc kho lưu trữ model phù hợp.
- Vì repository Public, người khác có thể tải mã nguồn và checkpoint. Chỉ đưa lên những file m chấp nhận công khai.
- Ứng dụng Community Cloud không có GPU, nên suy luận dùng CPU và có thể chậm hơn Kaggle.
- Ứng dụng không có lượt truy cập trong 12 giờ có thể chuyển sang trạng thái ngủ. Người truy cập có thể bấm nút đánh thức ứng dụng trên trang để mở lại.

## 5. Phạm vi ứng dụng

- Upload ảnh JPG/JPEG/PNG/WEBP.
- Phát hiện hai nhãn `with_mask` và `without_mask`.
- Hiển thị Bounding Box, nhãn và Confidence.
- Thống kê số lượng phát hiện theo lớp.
- Tải ảnh kết quả về máy.

Trong dataset của bài thực hành, `without_mask` bao gồm cả trường hợp không đeo và đeo khẩu trang sai vị trí.
