import csv
import os
from src.config.path_config import OutputVideoPath, OutputImagePath, OutputFilePath, DataCheckMath

class FileLogger:

    @staticmethod
    def get_output_file_log(data, camera, check_col=True):
        file_name = OutputFilePath.get_output_file_path(camera)
        data['Observation_Time'] = data['Observation_Time'].isoformat()
        data = [value for key, value in data.items()]

        if check_col:
            if not os.path.exists(file_name):
                with open(file_name, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        ["Observation_Time", "Location", "Area", "Actor_Staff_ID", "Actor_Visitor_ID", "Camera_Name",
                         "Event_Type", "Region"])

            with open(file_name, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(data)
        else:
            if not os.path.exists(file_name):
                with open(file_name, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        ["Observation_Time", "Location", "Area", "Actor_Visitor_ID", "Camera_Name",
                         "Event_Type", "Region"])

            with open(file_name, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(data)

class VideoLogger:

    @staticmethod
    def get_output_video_log(camera):
        file_name = OutputVideoPath.get_output_video_path(camera)
        return file_name


class ImageLogger:

    @staticmethod
    def get_output_image_log(uu_id, camera):
        file_name = OutputImagePath.get_output_image_path(uu_id, camera)
        return file_name



class DataCheckMathLog:

    @staticmethod
    def get_match_log(data, camera):
        file_name = DataCheckMath.get_match(camera)
        data = [value for key, value in data.items()]
        if not os.path.exists(file_name):
            with open(file_name, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['act_id', 'mat_id', 'score'])

        with open(file_name, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(data)
