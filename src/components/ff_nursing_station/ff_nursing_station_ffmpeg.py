import cv2
import numpy as np
from src.utils.initialize_models import initialize_yolo_v8_openvino_model
from shapely.geometry import Polygon
from src.utils.helpers import send_email_alert, get_current_timestamp, in_region
import uuid
from src.utils.logger import FileLogger, ImageLogger, VideoLogger
import os
from pathlib import Path
import datetime
import pytz
import time
import subprocess
import json
TIMEZONE = pytz.timezone('Asia/Kolkata')

model = initialize_yolo_v8_openvino_model()
yolo_class_names = model.names


# STAFF REGIONS
STAFF_COUNTER_1 = np.array([[929, 957], [483, 757],[719, 450], [1080, 669]])
STAFF_COUNTER_2 = np.array([[1080, 669], [719, 450],[945, 158], [1199, 325]])

STAFF_COUNTER_1_POLY = Polygon(STAFF_COUNTER_1)
STAFF_COUNTER_2_POLY = Polygon(STAFF_COUNTER_2)

# VISITOR REGION
VISITOR_COUNTER_1 = np.array([[264, 809], [91, 540], [454, 208], [686, 373]])
VISITOR_COUNTER_2 = np.array([[686, 373], [454, 208], [684, 0], [960, 85]])

VISITOR_COUNTER_1_POLY = Polygon(VISITOR_COUNTER_1)
VISITOR_COUNTER_2_POLY = Polygon(VISITOR_COUNTER_2)


PRESENCE_THRESHOLD_SECONDS = 10
MAX_AGE_STATE_CLEANUP_SECONDS = 5  # How long to keep state for a track that hasn't been seen by our logic
LOCATION = "Kangaroo Care Hospital"
CAMERA_NAME = "FF Nursing Station Camera"
AREA = "FF Nursing Station"
FFMPEG_PATH = r"C:\ffmpeg\bin\ffmpeg.exe"

def start_ffmpeg(input_stream):
    ffmpeg_cmd = [
        FFMPEG_PATH,
        "-loglevel", "error",  # Silence logs (only show critical errors)
        "-hide_banner",  # Hide FFmpeg startup text

        # --- 1. Initialize Intel QSV Hardware Context ---
        "-init_hw_device", "qsv=hw",
        "-filter_hw_device", "hw",

        # --- 2. Decode using Intel HEVC (H.265) ---
        "-c:v", "hevc_qsv",

        # --- 3. Keep frames in GPU memory initially ---
        "-hwaccel", "qsv",
        "-hwaccel_output_format", "qsv",

        # --- RTSP Optimization Flags ---
        "-rtsp_transport", "tcp",
        "-fflags", "nobuffer",
        "-flags", "low_delay",

        "-i", input_stream,

        # --- 4. Filter Chain: GPU Format -> Download -> CPU BGR ---
        "-vf", "vpp_qsv=format=nv12,hwdownload,format=nv12,format=bgr24",

        "-an",  # No audio
        "-f", "rawvideo",  # Output raw pixels
        "-"  # Output to stdout pipe
    ]

    print("⚡ Connecting to RTSP stream (Intel HEVC_QSV Hardware Accelerated)...")

    # We use DEVNULL for stderr to keep console clean,
    # since we know the configuration works.
    return subprocess.Popen(
        ffmpeg_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL
    )


def reconnect(input_stream):
    print("❌ Stream Lost. Reconnecting in 3 seconds...")
    time.sleep(3)
    return start_ffmpeg(input_stream)

def get_stream_info(rtsp_url):
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-of", "json",
        rtsp_url
    ]

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    info = json.loads(result.stdout)

    stream = info["streams"][0]
    width = stream["width"]
    height = stream["height"]

    num, den = map(int, stream["r_frame_rate"].split("/"))
    fps = num / den if den != 0 else 25

    return width, height, fps



def get_ff_nursing_station_detection(video_path1, step_size, save_video, formatted_datetime):
    print("🔍 Detecting stream resolution...")
    cap = cv2.VideoCapture(video_path1, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        print("Error: Could not open video source.")
        exit()

    out_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    out_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    process = start_ffmpeg(video_path1)
    check_opened = True


    raw_logs = []

    # CUSTOM_TIME_ZONE_STR = formatted_datetime
    # CUSTOM_TIME_OBJECT = datetime.datetime.strptime(CUSTOM_TIME_ZONE_STR, "%d/%m/%Y %H:%M:%S")

    tracked_individuals_state = {}
    tracked_un_auth_entry = set()
    active_interactions = {}
    visitor_entry_exit_track = {}

    last_staff_seen_at_counter = {'STAFF_COUNTER_1': time.time(), 'STAFF_COUNTER_2': time.time(),}
    staff_absence_alert_sent = {'STAFF_COUNTER_1': False, 'STAFF_COUNTER_2': False,}
    last_absence_alert_time = {'STAFF_COUNTER_1': time.time(), 'STAFF_COUNTER_2': time.time(),}

    counter_polygons = {
        "SC1": STAFF_COUNTER_1_POLY, "SC2": STAFF_COUNTER_2_POLY,
        "VC1": VISITOR_COUNTER_1_POLY, "VC2": VISITOR_COUNTER_2_POLY,
    }
    counter_pair_map = {"SC1": "VC1", "VC1": "SC1", "SC2": "VC2", "VC2": "SC2",}
    counter_staff_zones = {"SC1", "SC2",}
    counter_visitor_zones = {"VC1", "VC2",}


    cv2.namedWindow("FF Nursing Station", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("FF Nursing Station", 1000, 700)

    frame_index = 0
    step_size = step_size
    last_processed_video_time_sec = 0.0
    last_reconnect_attempt_cctv_down = 0
    last_reconnect_attempt_frame_connection_loss = 0
    save_duration = 600
    start_time = time.time()
    video_writer = None
    RECONNECT_DELAY_SECONDS = 29

    bla_cctv_down_time = 0
    bla_cctv_down_time_2 = 0
    alert_sent_count = 0
    alert_clear_data_logs = 0
    check_time_active = int(time.time())
    alert_sent_check = False

    while True:

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quitting...")
            break

        current_video_time_sec = int(time.time())

        try:

            raw_frame = process.stdout.read(out_w * out_h * 3)
            if not raw_frame:

                print("TF Dilatation Camera 2 Frame read failed. Connection lost.")

                cctv_current_time = get_current_timestamp()
                cctv_logs_data = {"Observation_Time": cctv_current_time,
                                  "Location": LOCATION,
                                  "Area": AREA,
                                  "Actor_Staff_ID": "NA",
                                  "Actor_Visitor_ID": "NA",
                                  "Camera_Name": CAMERA_NAME,
                                  "Event_Type": "Video Stream Interrupted",
                                  "Region": "NA",
                                  }

                current_time = time.time()
                if alert_sent_count < 1:
                    FileLogger.get_output_file_log(cctv_logs_data, 'tf_dilatation_cam2', check_col="room")
                    last_reconnect_attempt_frame_connection_loss = current_time
                    alert_sent_count += 1
                    alert_sent_check = True

                    # down_cctv = cctv_down_alert(CAMERA_NAME,
                    #                             get_current_timestamp())
                    # send_cctv_down_email(down_cctv['subject'], down_cctv['email_body'])
                    # al_log = {
                    #     "Observation_Time": get_current_timestamp(),
                    #     "Location": LOCATION,
                    #     "Area": AREA,
                    #     "Camera_Name": CAMERA_NAME,
                    #     "Event_Type": "Video Stream Interrupted",
                    #     "Region": "Waiting Hall (Dilatation)",
                    # }
                    # DBLogger.get_email_alert_db_table_log(al_log)

                process.kill()
                process = reconnect(video_path1)

            else:
                if alert_sent_check:
                    cctv_current_time = get_current_timestamp()
                    cctv_logs_data = {"Observation_Time": cctv_current_time,
                                      "Location": LOCATION,
                                      "Area": AREA,
                                      "Actor_Staff_ID": "NA",
                                      "Actor_Visitor_ID": "NA",
                                      "Camera_Name": CAMERA_NAME,
                                      "Event_Type": "Video Stream Resumed",
                                      "Region": "NA"
                                      }
                    FileLogger.get_output_file_log(cctv_logs_data, 'tf_dilatation_cam2', check_col="room")
                    alert_sent_count = 0
                    alert_sent_check = False

                    # up_cctv = cctv_up_alert(CAMERA_NAME,
                    #                         get_current_timestamp())
                    # send_cctv_down_email(up_cctv['subject'], up_cctv['email_body'])
                    #
                    # al_log = {
                    #     "Observation_Time": get_current_timestamp(),
                    #     "Location": LOCATION,
                    #     "Area": AREA,
                    #     "Camera_Name": CAMERA_NAME,
                    #     "Event_Type": "Video Stream Resumed",
                    #     "Region": "Waiting Hall (Dilatation)",
                    # }
                    # DBLogger.get_email_alert_db_table_log(al_log)

                frame = np.frombuffer(raw_frame, np.uint8).reshape((out_h, out_w, 3))
                frame = frame.copy()  # Make writeable

                if frame_index % step_size != 0:
                    frame_index += 1
                    continue

                if save_video and check_opened:
                    if video_writer is None:
                        # Create a new file for each 10 min clip
                        filename = VideoLogger.get_output_video_log('ff_nursing_station')
                        fourcc = cv2.VideoWriter.fourcc(*'mp4v')
                        video_writer = cv2.VideoWriter(filename, fourcc, fps, (out_w, out_h))

                    video_writer.write(frame)

                    if time.time() - start_time >= save_duration:
                        if video_writer is not None:
                            video_writer.release()
                        start_time = time.time()
                        video_writer = None


                # YOLO Detection
                results = model.track(
                    frame,
                    persist=True,  # VERY IMPORTANT for ID persistence
                    conf=0.45,
                    iou=0.45,
                    classes=[0],  # same as before
                    verbose=False,
                    device="intel:gpu"
                )

                if not results or results[0].boxes is None:
                    continue

                boxes = results[0].boxes

                current_frame_track_ids = set()
                staff_present_at_counter_1_this_frame = False
                staff_present_at_counter_2_this_frame = False
                staff_present_at_counter_3_this_frame = False

                for box in boxes:
                    if box.id is None:
                        continue

                    track_id = int(box.id.item())
                    current_frame_track_ids.add(track_id)

                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                    cls_id = int(box.cls.item())
                    obj_cls_name = yolo_class_names[cls_id]

                    # -------------------------------
                    # Initialize track state
                    # -------------------------------
                    if track_id not in tracked_individuals_state:
                        tracked_individuals_state[track_id] = {
                            'class': obj_cls_name,
                            'entry_time_counter': None,
                            'current_counter_zone': None,
                            'last_seen_time': current_video_time_sec,
                            'is_eligible': False,
                            'bbox': (x1, y1, x2, y2),
                            'UUID': uuid.uuid4().hex
                        }
                    else:
                        tracked_individuals_state[track_id]['last_seen_time'] = current_video_time_sec
                        tracked_individuals_state[track_id]['class'] = obj_cls_name
                        tracked_individuals_state[track_id]['bbox'] = (x1, y1, x2, y2)

                        # -------------------------------
                        # Zone-based class override
                        # -------------------------------
                        if tracked_individuals_state[track_id]['current_counter_zone'] in counter_visitor_zones:
                            tracked_individuals_state[track_id]['class'] = "customer"
                        elif tracked_individuals_state[track_id]['current_counter_zone'] in counter_staff_zones:
                            tracked_individuals_state[track_id]['class'] = "staff"

                    current_person_state = tracked_individuals_state[track_id]
                    person_is_staff_or_doctor = current_person_state['class'] in ['staff', 'doctor', 'person']

                    new_counter_zone = None
                    for zone_name, zone_poly in counter_polygons.items():
                        if in_region((cx, cy), zone_poly):
                            new_counter_zone = zone_name
                            break

                    if new_counter_zone != current_person_state['current_counter_zone']:
                        current_person_state['current_counter_zone'] = new_counter_zone
                        current_person_state[
                            'entry_time_counter'] = current_video_time_sec if new_counter_zone else None
                        current_person_state['is_eligible'] = False

                    if current_person_state['current_counter_zone'] and \
                            (current_person_state['entry_time_counter'] or current_person_state[
                                'entry_time_counter'] >= 0) and \
                            not current_person_state['is_eligible']:
                        if (current_video_time_sec - current_person_state[
                            'entry_time_counter']) > PRESENCE_THRESHOLD_SECONDS:
                            current_person_state['is_eligible'] = True

                            # if tracked_individuals_state[track_id]['class'] == 'customer':
                            #     similarity = search_similar_crop(frame[y1:y2, x1:x2],
                            #                                      tracked_individuals_state[track_id]['UUID'])
                            #     if similarity is not None:
                            #         tracked_individuals_state[track_id]['UUID'] = similarity

                    label_color = (255, 255, 255)
                    label = f"{obj_cls_name} ID:{track_id}"
                    if track_id in tracked_individuals_state:
                        state = tracked_individuals_state[track_id]
                        uu_id = state['UUID']

                        crop = frame[y1:y2, x1:x2]
                        if state['is_eligible']:
                            label = f"{obj_cls_name} ID:{track_id}"
                            label += " (E)"
                            label_color = (0, 255, 0)

                            if frame_index % 50 == 0:
                                crop_filename = f"{ImageLogger.get_output_image_log(uu_id, 'ff_nursing_station')}{frame_index}.jpg"
                                image_files = sorted(
                                    Path(ImageLogger.get_output_image_log(uu_id, 'ff_nursing_station')).glob(
                                        "*.jpg"),
                                    key=os.path.getctime)
                                if len(image_files) <= 6 and state['class'] == 'customer':
                                    cv2.imwrite(crop_filename, crop)
                                #     store_crop_in_qdrant(crop, uu_id)
                        elif state['current_counter_zone']:
                            label_color = (0, 255, 255)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), label_color, 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, label_color, 2)

                    if person_is_staff_or_doctor:
                        if current_person_state['current_counter_zone'] == "SC1":
                            staff_present_at_counter_1_this_frame = True
                            last_staff_seen_at_counter['STAFF_COUNTER_1'] = current_video_time_sec
                            staff_absence_alert_sent['STAFF_COUNTER_1'] = False
                        elif current_person_state['current_counter_zone'] == "SC2":
                            staff_present_at_counter_2_this_frame = True
                            last_staff_seen_at_counter['STAFF_COUNTER_2'] = current_video_time_sec
                            staff_absence_alert_sent['STAFF_COUNTER_2'] = False

                stale_ids_to_remove_from_state = []
                for tid, data in tracked_individuals_state.items():
                    if tid not in current_frame_track_ids and \
                            (current_video_time_sec - data['last_seen_time'] > MAX_AGE_STATE_CLEANUP_SECONDS):
                        stale_ids_to_remove_from_state.append(tid)

                for tid_stale in stale_ids_to_remove_from_state:
                    keys_to_remove_from_active = []
                    keys_to_remove_from_entry_exit = []
                    stale_person_last_seen = tracked_individuals_state[tid_stale]['last_seen_time']

                    for interaction_key, interaction_data in active_interactions.items():

                        s_id_ia, v_id_ia, counter_num = interaction_key
                        if tid_stale == s_id_ia or tid_stale == v_id_ia:
                            keys_to_remove_from_active.append(interaction_key)
                            entry_time_ia = interaction_data['entry_time']
                            event_desc_ia = interaction_data['event']
                            catch_current_time = get_current_timestamp()

                            raw_logs_data = {
                                "Observation_Time": catch_current_time,
                                "Location": LOCATION,
                                "Area": AREA,
                                "Actor_Staff_ID": interaction_data['S_UUID_ID'],
                                "Actor_Visitor_ID": interaction_data['V_UUID_ID'],
                                "Camera_Name": CAMERA_NAME,
                                "Event_Type": "Event Exit",
                                "Region": f"Counter {counter_num}",
                            }

                            FileLogger.get_output_file_log(raw_logs_data, 'ff_nursing_station')

                    for interaction_key, interaction_data in visitor_entry_exit_track.items():
                        v_id_ia, counter_num = interaction_key
                        if tid_stale == v_id_ia:
                            keys_to_remove_from_entry_exit.append(interaction_key)
                            entry_time_ia = interaction_data['entry_time']
                            event_desc_ia = f"Customer Exit at Counter {counter_num}"

                            catch_current_time = get_current_timestamp()

                            raw_logs_data = {
                                "Observation_Time": catch_current_time,
                                "Location": LOCATION,
                                "Area": AREA,
                                "Actor_Staff_ID": "NA",
                                "Actor_Visitor_ID": interaction_data['V_UUID_ID'],
                                "Camera_Name": CAMERA_NAME,
                                "Event_Type": f"Customer Exit",
                                "Region": f"Counter {counter_num}",
                            }

                            FileLogger.get_output_file_log(raw_logs_data, 'ff_nursing_station')

                    for key_to_remove in keys_to_remove_from_active:
                        if key_to_remove in active_interactions:
                            del active_interactions[key_to_remove]

                    for key_to_remove in keys_to_remove_from_entry_exit:
                        if key_to_remove in visitor_entry_exit_track:
                            del visitor_entry_exit_track[key_to_remove]

                    if tid_stale in tracked_individuals_state:
                        del tracked_individuals_state[tid_stale]

                eligible_staff = {}
                eligible_visitors = {}
                for tid, data in tracked_individuals_state.items():
                    if data['is_eligible'] and data['current_counter_zone']:
                        cls = data['class']
                        zone = data['current_counter_zone']
                        if cls in ['person', 'staff', 'doctor']:
                            eligible_staff.setdefault(zone, []).append(tid)
                        if cls in ['person', 'visitor', 'customer']:  # elif
                            eligible_visitors.setdefault(zone, []).append(tid)

                for staff_zone in counter_staff_zones:
                    visitor_zone = counter_pair_map.get(staff_zone)
                    if not visitor_zone: continue
                    counter_num_str = staff_zone[-1]

                    if visitor_zone in eligible_visitors:
                        for v_id in eligible_visitors[visitor_zone]:
                            interaction_key = (v_id, counter_num_str)
                            if interaction_key not in visitor_entry_exit_track:
                                v_class = tracked_individuals_state[v_id]['class'].capitalize()
                                V_UUID_ID = tracked_individuals_state[v_id]['UUID']
                                # print(f"Just Visitor No Staff {v_class} - {V_UUID_ID}")
                                event_desc = f"Customer Entered at Counter {counter_num_str}"
                                visitor_entry_exit_track[interaction_key] = {
                                    'entry_time': current_video_time_sec, 'event': event_desc,
                                    'V_UUID_ID': V_UUID_ID, "CLASS": v_class
                                }
                                catch_current_time = get_current_timestamp()

                                raw_logs_data = {
                                    "Observation_Time": catch_current_time,
                                    "Location": LOCATION,
                                    "Area": AREA,
                                    "Actor_Staff_ID": "NA",
                                    "Actor_Visitor_ID": V_UUID_ID,
                                    "Camera_Name": CAMERA_NAME,
                                    "Event_Type": f"Customer Entry",
                                    "Region": f"Counter {counter_num_str}",
                                }
                                FileLogger.get_output_file_log(raw_logs_data, 'ff_nursing_station')

                    if staff_zone in eligible_staff and visitor_zone in eligible_visitors:
                        for s_id in eligible_staff[staff_zone]:
                            for v_id in eligible_visitors[visitor_zone]:
                                interaction_key = (s_id, v_id, counter_num_str)
                                if interaction_key not in active_interactions:
                                    s_class = tracked_individuals_state[s_id]['class'].capitalize()
                                    v_class = tracked_individuals_state[v_id]['class'].capitalize()
                                    S_UUID_ID = tracked_individuals_state[s_id]['UUID']
                                    V_UUID_ID = tracked_individuals_state[v_id]['UUID']
                                    event_desc = f"Staff interacting with Customer at Counter {counter_num_str}"
                                    active_interactions[interaction_key] = {
                                        'entry_time': current_video_time_sec, 'event': event_desc,
                                        'S_UUID_ID': S_UUID_ID,
                                        'V_UUID_ID': V_UUID_ID
                                    }
                                    catch_current_time = get_current_timestamp()

                                    raw_logs_data = {
                                        "Observation_Time": catch_current_time,
                                        "Location": LOCATION,
                                        "Area": AREA,
                                        "Actor_Staff_ID": S_UUID_ID,
                                        "Actor_Visitor_ID": V_UUID_ID,
                                        "Camera_Name": CAMERA_NAME,
                                        "Event_Type": "Event Entry",
                                        "Region": f"Counter {counter_num_str}",
                                    }
                                    FileLogger.get_output_file_log(raw_logs_data, 'ff_nursing_station')

                ended_interaction_keys = []
                for key, data in active_interactions.items():
                    s_id, v_id, counter_num_str = key
                    staff_state_ok = (s_id in tracked_individuals_state and
                                      tracked_individuals_state[s_id]['is_eligible'] and
                                      tracked_individuals_state[s_id]['current_counter_zone'] == f"SC{counter_num_str}")
                    visitor_state_ok = (v_id in tracked_individuals_state and
                                        tracked_individuals_state[v_id]['is_eligible'] and
                                        tracked_individuals_state[v_id][
                                            'current_counter_zone'] == f"VC{counter_num_str}")

                    if not (staff_state_ok and visitor_state_ok):
                        ended_interaction_keys.append(key)
                        entry_time = data['entry_time']
                        exit_time = current_video_time_sec  # Default exit time

                        # Refine exit time if one person left earlier and is no longer tracked or eligible
                        staff_last_seen = tracked_individuals_state.get(s_id, {}).get('last_seen_time',
                                                                                      current_video_time_sec)
                        visitor_last_seen = tracked_individuals_state.get(v_id, {}).get('last_seen_time',
                                                                                        current_video_time_sec)

                        if not staff_state_ok and not visitor_state_ok:  # Both left eligibility/zone
                            exit_time = max(staff_last_seen, visitor_last_seen)  # When the last one was seen eligible
                        elif not staff_state_ok:  # Staff left
                            exit_time = staff_last_seen
                        elif not visitor_state_ok:  # Visitor left
                            exit_time = visitor_last_seen

                        catch_current_time = get_current_timestamp()

                        event_desc = data['event']

                        raw_logs_data = {
                            "Observation_Time": catch_current_time,
                            "Location": LOCATION,
                            "Area": AREA,
                            "Actor_Staff_ID": data['S_UUID_ID'],
                            "Actor_Visitor_ID": data['V_UUID_ID'],
                            "Camera_Name": CAMERA_NAME,
                            "Event_Type": "Event Exit",
                            "Region": f"Counter {counter_num_str}",
                        }
                        FileLogger.get_output_file_log(raw_logs_data, 'ff_nursing_station')

                ended_visitor_entry_exit_track = []
                for key, data in visitor_entry_exit_track.items():
                    v_id, counter_num_str = key

                    visitor_state_ok = (v_id in tracked_individuals_state and
                                        tracked_individuals_state[v_id]['is_eligible'] and
                                        tracked_individuals_state[v_id][
                                            'current_counter_zone'] == f"VC{counter_num_str}")

                    if not visitor_state_ok:
                        ended_visitor_entry_exit_track.append(key)
                        entry_time = data['entry_time']
                        exit_time = current_video_time_sec  # Default exit time

                        visitor_last_seen = tracked_individuals_state.get(v_id, {}).get('last_seen_time',
                                                                                        current_video_time_sec)

                        if not visitor_state_ok:
                            exit_time = visitor_last_seen

                        event_desc = f"Customer Exit at Counter {counter_num_str}"

                        catch_current_time = get_current_timestamp()

                        raw_logs_data = {
                            "Observation_Time": catch_current_time,
                            "Location": LOCATION,
                            "Area": AREA,
                            "Actor_Staff_ID": "NA",
                            "Actor_Visitor_ID": data['V_UUID_ID'],
                            "Camera_Name": CAMERA_NAME,
                            "Event_Type": f"Customer Exit",
                            "Region": f"Counter {counter_num_str}",
                        }
                        FileLogger.get_output_file_log(raw_logs_data, 'ff_nursing_station')

                for key in ended_interaction_keys:
                    if key in active_interactions:
                        del active_interactions[key]

                for key in ended_visitor_entry_exit_track:
                    if key in visitor_entry_exit_track:
                        del visitor_entry_exit_track[key]

                TIMEOUT_SECONDS_STAFF_ABSENCE = 300
                staff_presence_flags = [
                    staff_present_at_counter_1_this_frame,
                    staff_present_at_counter_2_this_frame,
                ]

                for counter_key_enum, staff_counter_name in enumerate(['STAFF_COUNTER_1', 'STAFF_COUNTER_2']):
                    is_present_this_frame = staff_presence_flags[counter_key_enum]
                    if not is_present_this_frame:
                        if (current_video_time_sec - last_staff_seen_at_counter[
                            staff_counter_name] > TIMEOUT_SECONDS_STAFF_ABSENCE and
                                not staff_absence_alert_sent[staff_counter_name] and
                                current_video_time_sec - last_absence_alert_time[
                                    staff_counter_name] > TIMEOUT_SECONDS_STAFF_ABSENCE):
                            catch_current_time = get_current_timestamp()
                            msg = f"No staff/doctor at {staff_counter_name} for over 5 minutes {current_video_time_sec}"

                            raw_logs_data = {
                                "Observation_Time": catch_current_time,
                                "Location": LOCATION,
                                "Area": AREA,
                                "Actor_Staff_ID": "NA",
                                "Actor_Visitor_ID": "NA",
                                "Camera_Name": CAMERA_NAME,
                                "Event_Type": "No Staff",
                                "Region": f"Counter {counter_key_enum + 1}",
                            }
                            FileLogger.get_output_file_log(raw_logs_data, 'ff_nursing_station')

                            send_email_alert(msg)
                            # staff_absence_alert_sent[staff_counter_name] = True
                            last_absence_alert_time[staff_counter_name] = current_video_time_sec
                    else:
                        staff_absence_alert_sent[staff_counter_name] = False

                cv2.polylines(frame, [STAFF_COUNTER_1], True, (255, 0, 0), 2)
                cv2.polylines(frame, [STAFF_COUNTER_2], True, (0, 255, 0), 2)

                cv2.polylines(frame, [VISITOR_COUNTER_1], True, (0, 165, 255), 2)
                cv2.polylines(frame, [VISITOR_COUNTER_2], True, (255, 0, 255), 2)

                y_offset = 45
                cv2.putText(frame, f"Time: {get_current_timestamp()}",
                            (1300 - 380, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 0), 2)
                y_offset += 30
                sc1_s = len(eligible_staff.get("SC1", []))
                sc2_s = len(eligible_staff.get("SC2", []))

                vc1_v = len(eligible_visitors.get("VC1", []))
                vc2_v = len(eligible_visitors.get("VC2", []))

                cv2.putText(frame, f"E SC1 Staff: {sc1_s}", (out_w - 300, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 0),
                            2)
                y_offset += 30
                cv2.putText(frame, f"E SC2 Staff: {sc2_s}", (out_w - 300, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 0),
                            2)

                y_offset += 30
                cv2.putText(frame, f"E VC1 Visitors: {vc1_v}", (out_w - 300, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 0), 2)
                y_offset += 30
                cv2.putText(frame, f"E VC2 Visitors: {vc2_v}", (out_w - 300, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 0), 2)

                y_offset += 30
                cv2.putText(frame, f"Active Interactions: {len(active_interactions)}", (out_w - 300, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

                cv2.imshow("FF Nursing Station", frame)

                # Update the time of the last successfully processed frame
                last_processed_video_time_sec = current_video_time_sec
                frame_index += 1

        except Exception as e:
            print("Stream Error:", e)
            process.kill()
            process = reconnect(video_path1)




    # --- Loop Ends ---

    print(f"Video processing finished. Last processed frame time: {last_processed_video_time_sec:.2f}s")


    if len(active_interactions) > 0:
        print(f"Logging {len(active_interactions)} remaining active interactions...")
    for key, data in active_interactions.items():
        s_id, v_id, counter_num_str = key
        entry_time = data['entry_time']
        event_desc = data['event']
        catch_current_time = get_current_timestamp()

        raw_logs_data = {
            "Observation_Time": catch_current_time,
            "Location": LOCATION,
            "Area": AREA,
            "Actor_Staff_ID": data['S_UUID_ID'],
            "Actor_Visitor_ID": data['V_UUID_ID'],
            "Camera_Name": CAMERA_NAME,
            "Event_Type": "Event Exit",
            "Region": f"Counter {counter_num_str}",
        }

        FileLogger.get_output_file_log(raw_logs_data, 'ff_nursing_station')

    for key, data in visitor_entry_exit_track.items():
        v_id, counter_num_str = key
        event_desc = f"Customer Exit at Counter {counter_num_str}"
        catch_current_time = get_current_timestamp()

        raw_logs_data = {
            "Observation_Time": catch_current_time,
            "Location": LOCATION,
            "Area": AREA,
            "Actor_Staff_ID": "NA",
            "Actor_Visitor_ID": data['V_UUID_ID'],
            "Camera_Name": CAMERA_NAME,
            "Event_Type": f"Customer Exit",
            "Region": f"Counter {counter_num_str}",
        }

        FileLogger.get_output_file_log(raw_logs_data, 'ff_nursing_station')

    process.kill()
    if save_video and video_writer is not None:
        video_writer.release()
    cv2.destroyAllWindows()

    return raw_logs



video_path = r"rtsp://admin:Admin%40123@117.254.110.186:1058/Streaming/Channels/601"
steps = 5
save_video_log = False
for_date = "18/6/2025 09:25:01"
get_ff_nursing_station_detection(video_path, steps, save_video_log, for_date)
