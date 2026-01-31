import os
from datetime import datetime

class BaseConfigPath:
    base_dir = os.path.dirname(os.path.dirname(__file__))


class ModelsPath(BaseConfigPath):

    @staticmethod
    def get_yolo_v8_model_path():
        yolo_model_path = os.path.join(ModelsPath.base_dir, 'models/yolo/yolov8m.pt')
        output_dir = os.path.dirname(yolo_model_path)
        os.makedirs(output_dir, exist_ok=True)
        if not os.path.exists(yolo_model_path):
            raise FileNotFoundError('yolo_v8_model_path not found')
        return yolo_model_path

    @staticmethod
    def get_yolo_v8_seg_model_path():
        yolo_model_path = os.path.join(ModelsPath.base_dir, 'models/yolo/yolov8m-seg.pt')
        output_dir = os.path.dirname(yolo_model_path)
        os.makedirs(output_dir, exist_ok=True)
        if not os.path.exists(yolo_model_path):
            raise FileNotFoundError('yolo_v8_model_path not found')
        return yolo_model_path


class OutputFilePath(BaseConfigPath):

    @staticmethod
    def get_output_file_path(camera):
        now = datetime.now()
        time_block = now.hour // 2
        output_file_path = os.path.join(OutputFilePath.base_dir, f"output/{datetime.now().strftime('%Y-%m-%d')}/{camera}/logs/log_file.csv")
        output_dir = os.path.dirname(output_file_path)
        os.makedirs(output_dir, exist_ok=True)
        return output_file_path



class OutputVideoPath(BaseConfigPath):

    @staticmethod
    def get_output_video_path(camera):
        output_video_path = os.path.join(OutputVideoPath.base_dir, f"output/{datetime.now().strftime('%Y-%m-%d')}/{camera}/videos/{datetime.now().strftime('%H-%M-%S')}.mp4")
        output_dir = os.path.dirname(output_video_path)
        os.makedirs(output_dir, exist_ok=True)
        return output_video_path


class OutputImagePath(BaseConfigPath):

    @staticmethod
    def get_output_image_path(uu_id, camera):
        output_image_path = os.path.join(OutputImagePath.base_dir, f"output/{datetime.now().strftime('%Y-%m-%d')}/{camera}/images/{uu_id}/")
        output_dir = os.path.dirname(output_image_path)
        os.makedirs(output_dir, exist_ok=True)
        return output_image_path


class DataCheckMath(BaseConfigPath):
    @staticmethod
    def get_match(camera):
        output_file_path = os.path.join(DataCheckMath.base_dir,
                                        f"output/{datetime.now().strftime('%Y-%m-%d')}/{camera}/data_match.csv")
        output_dir = os.path.dirname(output_file_path)
        os.makedirs(output_dir, exist_ok=True)
        return output_file_path

