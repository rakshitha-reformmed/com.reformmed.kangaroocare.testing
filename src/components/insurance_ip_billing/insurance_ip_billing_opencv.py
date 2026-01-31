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
TIMEZONE = pytz.timezone('Asia/Kolkata')

model = initialize_yolo_v8_openvino_model()
yolo_class_names = model.names


# # STAFF REGIONS
# STAFF_COUNTER_1 = np.array([[310, 738], [499, 955], [906, 956], [997, 758], [602, 437]])
# STAFF_COUNTER_2 = np.array([[603, 435], [1006, 754], [1092, 466], [815, 215]])
# STAFF_COUNTER_3 = np.array([ [815, 215], [1100, 461], [1152, 258], [942, 117]])
#
# STAFF_COUNTER_1_POLY = Polygon(STAFF_COUNTER_1)
# STAFF_COUNTER_2_POLY = Polygon(STAFF_COUNTER_2)
# STAFF_COUNTER_3_POLY = Polygon(STAFF_COUNTER_3)
#
# # VISITOR REGION
# VISITOR_COUNTER_1 = np.array([[174, 833], [94, 545], [460, 253], [568, 455]])
# VISITOR_COUNTER_2 = np.array([[571, 456], [462, 249], [651, 102], [807, 280]])
# VISITOR_COUNTER_3 = np.array([ [807, 280], [652, 105], [733, 44], [934, 120]])
#
# VISITOR_COUNTER_1_POLY = Polygon(VISITOR_COUNTER_1)
# VISITOR_COUNTER_2_POLY = Polygon(VISITOR_COUNTER_2)
# VISITOR_COUNTER_3_POLY = Polygon(VISITOR_COUNTER_3)

# STAFF REGIONS for less res
STAFF_COUNTER_1 = np.array([[197, 376], [262, 477], [453, 476], [498, 372], [313, 243]])
STAFF_COUNTER_2 = np.array([[313, 243], [499, 370], [546, 231], [423, 104]])
STAFF_COUNTER_3 = np.array([[426, 110], [550, 232], [584, 122], [473, 41]])

STAFF_COUNTER_1_POLY = Polygon(STAFF_COUNTER_1)
STAFF_COUNTER_2_POLY = Polygon(STAFF_COUNTER_2)
STAFF_COUNTER_3_POLY = Polygon(STAFF_COUNTER_3)

# VISITOR REGION
VISITOR_COUNTER_1 = np.array([[95, 421], [12, 227], [148, 141], [234, 263]])
VISITOR_COUNTER_2 = np.array([[234, 262], [145, 141], [254, 60], [349, 158]])
VISITOR_COUNTER_3 = np.array([[349, 160], [257, 59], [363, 1], [450, 58]])

VISITOR_COUNTER_1_POLY = Polygon(VISITOR_COUNTER_1)
VISITOR_COUNTER_2_POLY = Polygon(VISITOR_COUNTER_2)
VISITOR_COUNTER_3_POLY = Polygon(VISITOR_COUNTER_3)


PRESENCE_THRESHOLD_SECONDS = 10
MAX_AGE_STATE_CLEANUP_SECONDS = 5  # How long to keep state for a track that hasn't been seen by our logic
LOCATION = "Kangaroo Care"
CAMERA_NAME = "Insurance IP Billing"
AREA = "Insurance IP Billing"


def get_insurance_ip_billing_detection(video_path1, step_size, save_video):
    # yolo_class_names = model.names
    raw_logs = []

    # CUSTOM_TIME_ZONE_STR = formatted_datetime
    # CUSTOM_TIME_OBJECT = datetime.datetime.strptime(CUSTOM_TIME_ZONE_STR, "%d/%m/%Y %H:%M:%S")

    tracked_individuals_state = {}
    tracked_un_auth_entry = set()
    active_interactions = {}
    visitor_entry_exit_track = {}

    last_staff_seen_at_counter = {'STAFF_COUNTER_1': time.time(),'STAFF_COUNTER_2': time.time(), 'STAFF_COUNTER_3': time.time()}
    staff_absence_alert_sent = {'STAFF_COUNTER_1': False,'STAFF_COUNTER_2': False, 'STAFF_COUNTER_3': False}
    last_absence_alert_time = {'STAFF_COUNTER_1': time.time(),'STAFF_COUNTER_2': time.time(), 'STAFF_COUNTER_3': time.time()}

    counter_polygons = {
        "SC1": STAFF_COUNTER_1_POLY, "SC2": STAFF_COUNTER_2_POLY, "SC3": STAFF_COUNTER_3_POLY,
        "VC1": VISITOR_COUNTER_1_POLY, "VC2": VISITOR_COUNTER_2_POLY,  "VC3": VISITOR_COUNTER_3_POLY
    }
    counter_pair_map = {"SC1": "VC1", "VC1": "SC1","SC2": "VC2", "VC2": "SC2", "SC3": "VC3", "VC3": "SC3"}
    counter_staff_zones = {"SC1", "SC2", "SC3"}
    counter_visitor_zones = {"VC1", "VC2", "VC3"}

    os.environ["OPENCV_VIDEOIO_PRIORITY_FFMPEG"] = "1"

    cap = cv2.VideoCapture(video_path1, cv2.CAP_FFMPEG)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

    frame_width, frame_height, fps, check_opened = None, None, None, False
    if cap.isOpened():
        print("Insurance IP Billing Camera Connected successfully!")
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 20
        check_opened = True

    # cv2.namedWindow("Insurance IP Billing", cv2.WINDOW_NORMAL)
    # cv2.resizeWindow("Insurance IP Billing", 1000, 700)

    frame_index = 0
    step_size = step_size
    last_processed_video_time_sec = 0.0
    last_reconnect_attempt_cctv_down = 0
    last_reconnect_attempt_frame_connection_loss = 0
    save_duration = 600
    start_time = time.time()
    video_writer = None
    RECONNECT_DELAY_SECONDS = 29

    while True:

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quitting...")
            break

        if cap is not None and cap.isOpened():
            ret, frame = cap.read()

            current_video_time_sec = int(time.time())
            # current_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            # current_video_time_sec = int(current_msec / 1000)

            if frame_index % step_size != 0:
                frame_index += 1
                continue

            if not ret:

                print("Insurance IP Billing Camera Frame read failed. Connection lost.")

                cctv_current_time = get_current_timestamp()
                cctv_logs_data = {
                    "Observation_Time": cctv_current_time,
                    "Location": LOCATION,
                    "Area": AREA,
                    "Actor_Staff_ID": "NA",
                    "Actor_Visitor_ID": "NA",
                    "Camera_Name": CAMERA_NAME,
                    "Event_Type": "Connection lost",
                    "Region": "NA",
                }


                current_time = time.time()
                if current_time - last_reconnect_attempt_frame_connection_loss > RECONNECT_DELAY_SECONDS:
                    FileLogger.get_output_file_log(cctv_logs_data, 'insurance_ip_billing')
                    # DBLogger.get_reception_area_db_table_log(cctv_logs_data)

                    last_reconnect_attempt_frame_connection_loss = current_time
                    cap.release()
                    cap = cv2.VideoCapture(video_path1, cv2.CAP_FFMPEG)


            else:
                if save_video and check_opened:
                    if video_writer is None:
                        # Create a new file for each 10 min clip
                        filename = VideoLogger.get_output_video_log('insurance_ip_billing')
                        fourcc = cv2.VideoWriter.fourcc(*'mp4v')
                        video_writer = cv2.VideoWriter(filename, fourcc, fps, (frame_width, frame_height))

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
                        # print(cx, cy)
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

                            if frame_index % 50 == 0 and state['class'] == 'customer':
                                crop_filename = f"{ImageLogger.get_output_image_log(uu_id, 'insurance_ip_billing')}{frame_index}.jpg"
                                image_files = sorted(
                                    Path(ImageLogger.get_output_image_log(uu_id, 'insurance_ip_billing')).glob("*.jpg"),
                                    key=os.path.getctime)
                                if len(image_files) <= 6 :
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
                        elif current_person_state['current_counter_zone'] == "SC3":
                            staff_present_at_counter_2_this_frame = True
                            last_staff_seen_at_counter['STAFF_COUNTER_3'] = current_video_time_sec
                            staff_absence_alert_sent['STAFF_COUNTER_3'] = False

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
                                "Region": f"Counter {counter_num}"
                            }

                            FileLogger.get_output_file_log(raw_logs_data, 'insurance_ip_billing')
                            # DBLogger.get_reception_area_db_table_log(raw_logs_data)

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
                                "Region": f"Counter {counter_num}"
                            }

                            FileLogger.get_output_file_log(raw_logs_data, 'insurance_ip_billing')
                            # DBLogger.get_reception_area_db_table_log(raw_logs_data)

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
                                x1, y1, x2, y2 = tracked_individuals_state[v_id]['bbox']
                                # print(f"Just Visitor No Staff {v_class} - {V_UUID_ID}")
                                event_desc = f"Customer Entered at Counter {counter_num_str}"
                                dummy_frame = frame.copy()
                                cv2.rectangle(dummy_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                                visitor_entry_exit_track[interaction_key] = {
                                    'entry_time': current_video_time_sec, 'event': event_desc,
                                    'V_UUID_ID': V_UUID_ID, "CLASS": v_class, 'alert_sent': current_video_time_sec,
                                    'bbox': (x1, y1, x2, y2), 'dummy_frame': dummy_frame,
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
                                    "Region": f"Counter {counter_num_str}"
                                }
                                FileLogger.get_output_file_log(raw_logs_data, 'insurance_ip_billing')
                                # DBLogger.get_reception_area_db_table_log(raw_logs_data)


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
                                        "Region": f"Counter {counter_num_str}"
                                    }
                                    FileLogger.get_output_file_log(raw_logs_data, 'insurance_ip_billing')
                                    # DBLogger.get_reception_area_db_table_log(raw_logs_data)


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
                            "Region": f"Counter {counter_num_str}"
                        }
                        FileLogger.get_output_file_log(raw_logs_data, 'insurance_ip_billing')
                        # DBLogger.get_reception_area_db_table_log(raw_logs_data)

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
                            "Region": f"Counter {counter_num_str}"
                        }
                        FileLogger.get_output_file_log(raw_logs_data, 'insurance_ip_billing')
                        # DBLogger.get_reception_area_db_table_log(raw_logs_data)


                for key in ended_interaction_keys:
                    if key in active_interactions:
                        del active_interactions[key]

                for key in ended_visitor_entry_exit_track:
                    if key in visitor_entry_exit_track:
                        del visitor_entry_exit_track[key]

                TIMEOUT_SECONDS_STAFF_ABSENCE = 900
                staff_presence_flags = [
                    staff_present_at_counter_1_this_frame,
                    staff_present_at_counter_2_this_frame,
                    staff_present_at_counter_3_this_frame
                ]

                for counter_key_enum, staff_counter_name in enumerate(['STAFF_COUNTER_1','STAFF_COUNTER_2', 'STAFF_COUNTER_3']):
                    is_present_this_frame = staff_presence_flags[counter_key_enum]
                    if not is_present_this_frame:
                        if (current_video_time_sec - last_staff_seen_at_counter[
                            staff_counter_name] > TIMEOUT_SECONDS_STAFF_ABSENCE and
                                not staff_absence_alert_sent[staff_counter_name] and
                                current_video_time_sec - last_absence_alert_time[
                                    staff_counter_name] > TIMEOUT_SECONDS_STAFF_ABSENCE):
                            catch_current_time = get_current_timestamp()
                            msg = f"No staff/doctor at {staff_counter_name} for over 15 minutes {current_video_time_sec}"

                            raw_logs_data = {
                                "Observation_Time": catch_current_time,
                                "Location": LOCATION,
                                "Area": AREA,
                                "Actor_Staff_ID": "NA",
                                "Actor_Visitor_ID": "NA",
                                "Camera_Name": CAMERA_NAME,
                                "Event_Type": "No Staff",
                                "Region": f"Counter {counter_key_enum + 1}"
                            }
                            FileLogger.get_output_file_log(raw_logs_data, 'insurance_ip_billing')
                            # DBLogger.get_reception_area_db_table_log(raw_logs_data)

                            # send_email_alert(msg)
                            # staff_absence_alert_sent[staff_counter_name] = True
                            last_absence_alert_time[staff_counter_name] = current_video_time_sec
                    else:
                        staff_absence_alert_sent[staff_counter_name] = False

                cv2.polylines(frame, [STAFF_COUNTER_1], True, (255, 0, 0), 2)
                cv2.polylines(frame, [STAFF_COUNTER_2], True, (255, 0, 0), 2)
                cv2.polylines(frame, [STAFF_COUNTER_3], True, (255, 0, 0), 2)

                cv2.polylines(frame, [VISITOR_COUNTER_1], True, (0, 165, 255), 2)
                cv2.polylines(frame, [VISITOR_COUNTER_2], True, (0, 165, 255), 2)
                cv2.polylines(frame, [VISITOR_COUNTER_3], True, (0, 165, 255), 2)

                y_offset = 45
                cv2.putText(frame, f"Time: {get_current_timestamp()}", (1300 - 380, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 0), 2)
                y_offset += 30
                sc1_s = len(eligible_staff.get("SC1", []))
                sc2_s = len(eligible_staff.get("SC2", []))
                sc3_s = len(eligible_staff.get("SC3", []))

                vc1_v = len(eligible_visitors.get("VC1", []))
                vc2_v = len(eligible_visitors.get("VC2", []))
                vc3_v = len(eligible_visitors.get("VC3", []))


                cv2.putText(frame, f"E SC1 Staff: {sc1_s}", (frame_width - 300, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0),
                            2)

                y_offset += 30
                cv2.putText(frame, f"E SC2 Staff: {sc2_s}", (frame_width - 300, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0),
                            2)
                y_offset += 30
                cv2.putText(frame, f"E SC3 Staff: {sc3_s}", (frame_width - 300, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 0),
                            2)


                y_offset += 30

                cv2.putText(frame, f"E VC1 Visitors: {vc1_v}", (frame_width - 300, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 0, 0), 2)

                y_offset += 30
                cv2.putText(frame, f"E VC2 Visitors: {vc2_v}", (frame_width - 300, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 0, 0), 2)

                y_offset += 30
                cv2.putText(frame, f"E VC3 Visitors: {vc3_v}", (frame_width - 300, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 0), 2)


                cv2.putText(frame, f"Active Interactions: {len(active_interactions)}", (frame_width - 300, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

                # cv2.imshow("Insurance IP Billing", frame)

                # Update the time of the last successfully processed frame
                last_processed_video_time_sec = current_video_time_sec
                frame_index += 1


        else:
            # Check if it's time to try reconnecting
            current_time = time.time()

            if current_time - last_reconnect_attempt_cctv_down > RECONNECT_DELAY_SECONDS:
                print("Insurance IP Billing CCTV Down / Reconnecting...")
                print(f"Attempting to reconnect to {video_path1}...")
                last_reconnect_attempt_cctv_down = current_time
                cctv_current_time = get_current_timestamp()

                cctv_logs_data = {
                    "Observation_Time": cctv_current_time,
                    "Location": LOCATION,
                    "Area": AREA,
                    "Actor_Staff_ID": "NA",
                    "Actor_Visitor_ID": "NA",
                    "Camera_Name": CAMERA_NAME,
                    "Event_Type": "CCTV Down",
                    "Region": "NA",
                }

                FileLogger.get_output_file_log(cctv_logs_data, 'insurance_ip_billing')
                # DBLogger.get_reception_area_db_table_log(cctv_logs_data)

                # Try to create a new capture object
                cap = cv2.VideoCapture(video_path1, cv2.CAP_FFMPEG)  # Using FFMPEG backend can be more robust

                if cap.isOpened():
                    print("Insurance IP Billing Camera Reconnected successfully!")
                    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 20
                    check_opened = True
                else:
                    print("Insurance IP Billing Camera Reconnect failed. Will try again...")
                    # Release the failed object to be safe
                    cap.release()
                    cap = None
                    check_opened = False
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

        FileLogger.get_output_file_log(raw_logs_data, 'insurance_ip_billing')
        # DBLogger.get_reception_area_db_table_log(raw_logs_data)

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

        FileLogger.get_output_file_log(raw_logs_data, 'insurance_ip_billing')
        # DBLogger.get_reception_area_db_table_log(raw_logs_data)


    cap.release()
    if save_video and video_writer is not None:
        video_writer.release()
    cv2.destroyAllWindows()

    return raw_logs



# video_path = r"rtsp://admin:Admin%40123@117.254.110.186:1058/Streaming/Channels/1501"
# steps = 5
# save_video_log = False
# # for_date = "08/10/2025 08:00:00"
# get_insurance_ip_billing_detection(video_path, steps, save_video_log)
