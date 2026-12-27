from pathlib import Path
from collections import Counter

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO


# ---------------------------------------------------------
# App configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Mask Wearing Detection | YOLO26n",
    page_icon="😷",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "best.pt"
CLASS_LABELS = ("with_mask", "without_mask")


# ---------------------------------------------------------
# Load the trained model once and reuse it across reruns
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Đang tải mô hình YOLO26n...")
def load_model(model_path: str):
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            "Không tìm thấy models/best.pt. "
            "Hãy thêm checkpoint Baseline imgsz=640 vào thư mục models."
        )
    return YOLO(str(path))


# ---------------------------------------------------------
# Header and sidebar
# ---------------------------------------------------------
st.title("😷 Mask Wearing Detection")
st.caption(
    "Phát hiện tình trạng đeo khẩu trang trong ảnh bằng YOLO26n "
    "đã fine-tune trên MaskFaceDataset-2026."
)

with st.sidebar:
    st.header("Cấu hình dự đoán")
    confidence = st.slider(
        "Ngưỡng Confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        help="Chỉ hiển thị các dự đoán có confidence từ ngưỡng này trở lên.",
    )
    st.write("Image size: **640**")
    st.write("Thiết bị suy luận: **CPU**")
    st.divider()
    st.caption("Mô hình: YOLO26n Baseline (imgsz=640)")
    st.caption("Nhãn: with_mask / without_mask")

st.info(
    "**Lưu ý về nhãn:** `without_mask` bao gồm cả trường hợp không đeo "
    "và trường hợp đeo khẩu trang sai vị trí theo cách ánh xạ nhãn của dataset."
)


# ---------------------------------------------------------
# Upload
# ---------------------------------------------------------
uploaded_file = st.file_uploader(
    "Tải ảnh cần kiểm tra",
    type=["jpg", "jpeg", "png", "webp"],
    help="Chọn một ảnh JPG, JPEG, PNG hoặc WEBP từ thiết bị.",
)

if uploaded_file is None:
    st.markdown(
        """
        ### Cách sử dụng
        1. Tải ảnh có một hoặc nhiều người lên.
        2. Điều chỉnh ngưỡng Confidence ở thanh bên nếu cần.
        3. Xem ảnh sau phát hiện, số lượng từng lớp và chi tiết Bounding Box.
        """
    )
    st.stop()


# ---------------------------------------------------------
# Inference and display
# ---------------------------------------------------------
try:
    image = Image.open(uploaded_file).convert("RGB")

    with st.spinner("Đang phân tích ảnh..."):
        model = load_model(str(MODEL_PATH))
        prediction = model.predict(
            source=image,
            imgsz=640,
            conf=confidence,
            device="cpu",
            verbose=False,
        )[0]

    annotated_bgr = prediction.plot()
    boxes = prediction.boxes

    st.subheader("Kết quả phát hiện")
    image_col, result_col = st.columns(2, gap="large")

    with image_col:
        st.markdown("**Ảnh đầu vào**")
        st.image(image, use_container_width=True)

    with result_col:
        st.markdown("**Ảnh sau khi phát hiện**")
        st.image(
            annotated_bgr,
            channels="BGR",
            use_container_width=True,
        )

    # Download annotated image
    from PIL import Image as PILImage
    import io

    annotated_rgb = annotated_bgr[:, :, ::-1]
    output_image = PILImage.fromarray(annotated_rgb)
    image_buffer = io.BytesIO()
    output_image.save(image_buffer, format="PNG")

    st.download_button(
        "Tải ảnh kết quả (PNG)",
        data=image_buffer.getvalue(),
        file_name="mask_detection_result.png",
        mime="image/png",
    )

    st.divider()

    if boxes is None or len(boxes) == 0:
        st.warning(
            "Không phát hiện được đối tượng thỏa mãn ngưỡng Confidence hiện tại. "
            "M có thể thử giảm ngưỡng Confidence."
        )
    else:
        detections = []
        counts = Counter()

        names = prediction.names

        for index, box in enumerate(boxes, start=1):
            class_id = int(box.cls.item())
            class_name = names[class_id]
            score = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            counts[class_name] += 1
            detections.append(
                {
                    "STT": index,
                    "Nhãn": class_name,
                    "Confidence": round(score, 4),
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
            "With mask", counts.get("with_mask", 0)
        )
        metric_cols[2].metric(
            "Without mask", counts.get("without_mask", 0)
        )

        st.subheader("Chi tiết dự đoán")
        st.dataframe(
            pd.DataFrame(detections),
            use_container_width=True,
            hide_index=True,
        )

except FileNotFoundError as error:
    st.error(str(error))
    st.markdown(
        "Kiểm tra lại cấu trúc project: `models/best.pt`."
    )
except Exception as error:
    st.error(f"Không thể xử lý ảnh: {error}")
    st.exception(error)
