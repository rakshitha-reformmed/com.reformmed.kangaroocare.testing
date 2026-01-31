import torch
from ultralytics import YOLO
from src.config.path_config import ModelsPath


device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device} for YOLO model")

class LoadModels:

    @staticmethod
    def load_yolo_v8_model():
        print("Loading YOLO v8 model: ", ModelsPath.get_yolo_v8_model_path())
        model = YOLO(ModelsPath.get_yolo_v8_model_path()).to(device)
        return model

    @staticmethod
    def load_yolo_v8_seg_model():
        print("Loading YOLO v8 model: ", ModelsPath.get_yolo_v8_seg_model_path())
        model = YOLO(ModelsPath.get_yolo_v8_seg_model_path()).to(device)
        return model








