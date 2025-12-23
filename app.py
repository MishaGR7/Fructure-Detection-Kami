import streamlit as st
from PIL import Image
from ultralytics import YOLO
import os


@st.cache_resource
def load_yolo_model(model_path: str):
    if os.path.exists(model_path):
        return YOLO(model_path)
    st.error(f"❌ Файл {model_path} не знайдено!")
    return None


class FractureModel:
    def __init__(self, model_path: str, conf_threshold: float = 0.25):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.model = load_yolo_model(self.model_path)

    def predict(self, image):
        if not self.model:
            return None
        return self.model.predict(
            image,
            conf=self.conf_threshold,
            augment=True
        )


class ImageAnalyzer:
    def __init__(self, fracture_model: FractureModel):
        self.fracture_model = fracture_model

    def get_plotted_image(self, results):
        return results[0].plot()[:, :, ::-1]

    def extract_boxes(self, results):
        return results[0].boxes

    def get_class_info(self, box):
        cls_id = int(box.cls[0])
        class_name = self.fracture_model.model.names[cls_id]
        confidence = float(box.conf[0])
        return class_name, confidence


class UIRenderer:
    @staticmethod
    def healthy_block(conf):
        return f"""
        <div class="info-box healthy">
            <b>✅ ЗДОРОВА КІСТКА</b><br>
            Впевненість: {conf*100:.1f}%
        </div>
        """

    @staticmethod
    def fracture_block(name, conf):
        return f"""
        <div class="info-box fracture">
            <b>🚨 ВИЯВЛЕНО: {name}</b><br>
            Впевненість: {conf*100:.1f}%
        </div>
        """

    @staticmethod
    def unknown_block():
        return """
        <div class="info-box unknown">
            ⚠️ Нічого не знайдено.
        </div>
        """


st.set_page_config(
    page_title="Fracture Detector",
    page_icon="🩻",
    layout="centered"
)

st.markdown("""
<style>
h1 { color: #2E7D32; text-align: center; font-family: sans-serif; }

.stFileUploader > div > button {
    background-color: #B2FF59;
    color: black;
    border: none;
}

.info-box {
    padding: 15px;
    border-radius: 10px;
    margin-bottom: 10px;
    font-family: sans-serif;
    font-size: 16px;
}

.fracture {
    background-color: #FFEBEE;
    border-left: 5px solid #FF5252;
    color: #B71C1C;
}

.healthy {
    background-color: #F1F8E9;
    border-left: 5px solid #76FF03;
    color: #33691E;
}

.unknown {
    background-color: #FFFDE7;
    border-left: 5px solid #FFD600;
    color: #F57F17;
}
</style>
""", unsafe_allow_html=True)


MODEL_PATH = "best.pt"
CONF_THRESHOLD = 0.25

fracture_model = FractureModel(MODEL_PATH, CONF_THRESHOLD)
analyzer = ImageAnalyzer(fracture_model)
ui = UIRenderer()


st.title("Діагностика Переломів")
st.write(
    "Система розпізнає 10 типів станів кісток, "
    "включаючи спіральні, поперечні переломи та здорові кістки."
)

uploaded_file = st.file_uploader(
    "Завантажте рентгенівський знімок",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file and fracture_model.model:
    image = Image.open(uploaded_file)

    if st.button("🔍 Сканувати знімок", type="primary", use_container_width=True):
        col1, col2 = st.columns([2, 1])

        with col1:
            with st.spinner("AI шукає патології..."):
                results = fracture_model.predict(image)
                plotted_img = analyzer.get_plotted_image(results)
                st.image(
                    plotted_img,
                    caption="Результат аналізу",
                    use_container_width=True
                )

        with col2:
            st.subheader("Звіт:")
            boxes = analyzer.extract_boxes(results)

            if len(boxes) == 0:
                st.markdown(ui.unknown_block(), unsafe_allow_html=True)
            else:
                for box in boxes:
                    class_name, conf = analyzer.get_class_info(box)
                    display_name = class_name.replace("_", " ").title()

                    if class_name.lower() == "healthy":
                        st.markdown(
                            ui.healthy_block(conf),
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            ui.fracture_block(display_name, conf),
                            unsafe_allow_html=True
                        )
