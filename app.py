from pathlib import Path
from collections import Counter
import io

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO


# ---------------------------------------------------------
# 1. Cấu hình ứng dụng
# ---------------------------------------------------------
st.set_page_config(
    page_title="Phát hiện tình trạng đeo khẩu trang",
    page_icon="😷",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "best.pt"


# ---------------------------------------------------------
# 2. Nạp mô hình một lần và tái sử dụng
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Đang tải mô hình...")
def load_model(model_path: str):
    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(
            "Không tìm thấy file models/best.pt. "
            "Vui lòng thêm checkpoint đã huấn luyện vào thư mục models."
        )
    return YOLO(str(model_file))


# ---------------------------------------------------------
# 3. Giao diện
# ---------------------------------------------------------
st.title("😷 Phát hiện tình trạng đeo khẩu trang")
st.caption(
    "Tải ảnh lên để phát hiện và phân loại tình trạng đeo khẩu trang."
)

with st.sidebar:
    st.subheader("Cấu hình dự đoán")
    confidence_threshold = st.slider(
        "Ngưỡng Confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        help="Chỉ hiển thị các dự đoán có Confidence lớn hơn hoặc bằng ngưỡng này.",
    )

st.info(
    "Lưu ý: Nhãn **without_mask** bao gồm cả trường hợp không đeo "
    "và trường hợp đeo khẩu trang sai vị trí theo cách ánh xạ nhãn của dữ liệu."
)

uploaded_file = st.file_uploader(
    "Chọn ảnh cần kiểm tra",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is None:
    st.markdown(
        """
        ### Hướng dẫn sử dụng
        1. Chọn ảnh có một hoặc nhiều người.
        2. Điều chỉnh ngưỡng Confidence nếu cần.
        3. Xem ảnh sau phát hiện và bảng thống kê kết quả.
        """
    )
    st.stop()


# ---------------------------------------------------------
# 4. Dự đoán
# ---------------------------------------------------------
try:
    input_image = Image.open(uploaded_file).convert("RGB")

    with st.spinner("Đang phân tích hình ảnh..."):
        model = load_model(str(MODEL_PATH))
        result = model.predict(
            source=input_image,
            imgsz=640,
            conf=confidence_threshold,
            device="cpu",
            verbose=False,
        )[0]

    annotated_bgr = result.plot()

    image_col, detected_col = st.columns(2, gap="large")

    with image_col:
        st.subheader("Ảnh đầu vào")
        st.image(input_image, use_container_width=True)

    with detected_col:
        st.subheader("Ảnh sau khi phát hiện")
        st.image(
            annotated_bgr,
            channels="BGR",
            use_container_width=True,
        )

    # Cho phép tải ảnh đã vẽ Bounding Box
    annotated_rgb = annotated_bgr[:, :, ::-1]
    annotated_image = Image.fromarray(annotated_rgb)
    image_buffer = io.BytesIO()
    annotated_image.save(image_buffer, format="PNG")

    st.download_button(
        "Tải ảnh kết quả",
        data=image_buffer.getvalue(),
        file_name="mask_detection_result.png",
        mime="image/png",
    )

    st.divider()

    # -----------------------------------------------------
    # 5. Thống kê và bảng chi tiết - GIỮ ĐẦY ĐỦ CÁC CỘT
    # -----------------------------------------------------
    detections = []
    class_counts = Counter()

    boxes = result.boxes

    if boxes is not None and len(boxes) > 0:
        for index, box in enumerate(boxes, start=1):
            class_id = int(box.cls.item())
            class_name = result.names[class_id]
            confidence = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            class_counts[class_name] += 1

            detections.append(
                {
                    "STT": index,
                    "Nhãn": class_name,
                    "Confidence": round(confidence, 4),
                    "X1": round(x1, 1),
                    "Y1": round(y1, 1),
                    "X2": round(x2, 1),
                    "Y2": round(y2, 1),
                }
            )

    st.subheader("Thống kê đối tượng")

    metric_cols = st.columns(3)
    metric_cols[0].metric("Tổng số đối tượng", len(detections))
    metric_cols[1].metric(
        "With mask",
        class_counts.get("with_mask", 0),
    )
    metric_cols[2].metric(
        "Without mask",
        class_counts.get("without_mask", 0),
    )

    st.subheader("Chi tiết dự đoán")

    if detections:
        detection_df = pd.DataFrame(
            detections,
            columns=[
                "STT",
                "Nhãn",
                "Confidence",
                "X1",
                "Y1",
                "X2",
                "Y2",
            ],
        )

        # Hiển thị toàn bộ các phát hiện và tất cả cột tọa độ.
        # Bảng có thể cuộn dọc nếu ảnh có nhiều đối tượng.
        st.dataframe(
            detection_df,
            use_container_width=True,
            hide_index=True,
            height=min(420, 38 * (len(detection_df) + 1) + 5),
        )
    else:
        st.warning(
            "Không phát hiện được đối tượng thỏa mãn ngưỡng Confidence hiện tại. "
            "Thử giảm ngưỡng Confidence để kiểm tra thêm."
        )

except FileNotFoundError as error:
    st.error(str(error))
except Exception as error:
    st.error(f"Không thể xử lý ảnh: {error}")
