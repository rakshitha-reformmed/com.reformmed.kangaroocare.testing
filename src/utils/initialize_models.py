# from src.utils.load_models import LoadModels, device
from ultralytics import YOLO
import os


base_dir = os.path.dirname(os.path.dirname(__file__))


print(base_dir)

# yolo_v8_model = LoadModels.load_yolo_v8_model()
# yolo_v8_seg_model = LoadModels.load_yolo_v8_seg_model()
# print("loading models............................. with", device)

# def initialize_yolo_v8_model():
#     return yolo_v8_model
#
# def initialize_yolo_v8_seg_model():
#     return yolo_v8_seg_model

def initialize_model():

    model_name = 'yolov8n.pt'
    openvino_dir = os.path.join(base_dir, 'utils/yolov8n_openvino_model')

    if not os.path.exists(openvino_dir):
        print("Loading YOLOv8n and exporting to OpenVINO (FP16)...")
        model = YOLO(model_name)

        model.export(format='openvino', half=True)

    print(f"Loading OpenVINO model from {openvino_dir}...")
    ov_model = YOLO(openvino_dir)

    return ov_model

yolov8n_openvino_model = initialize_model()


def initialize_yolo_v8_openvino_model():
    return yolov8n_openvino_model