
from src.components.canteen_reception.canteen_reception_opencv import get_canteen_reception_detection
from src.components.gf_obg_reception.gf_obg_reception_opencv import get_gf_obg_reception_detection
from src.components.gf_pharmacy.gf_pharmacy_opencv import get_gf_pharmacy_detection
from src.components.insurance_ip_billing.insurance_ip_billing_opencv import get_insurance_ip_billing_detection
from src.components.ip_billing.ip_billing_opencv import get_ip_billing_detection
from src.components.ivf_reception.ivf_reception_opencv import get_ivf_reception_detection
from src.components.pediatric_reception.pediatric_reception_opencv import get_pediatric_reception_detection
from src.components.pediatric_nursing_station.pediatric_nursing_station_opencv import get_pediatric_nursing_station_detection
from src.components.pediatric_pharmacy.pediatric_pharmacy_opencv import get_pediatric_pharmacy_detection
from src.components.sf_nursing_station.sf_nursing_station_opencv import get_sf_nursing_station_detection



import multiprocessing

if __name__ == "__main__":


    path1 = r"rtsp://admin:Kcbng%402025@117.254.110.186:1055/Streaming/Channels/1501"

    path2 = r"rtsp://admin:Admin%40123@117.254.110.186:1058/Streaming/Channels/1301"

    path3 = r"rtsp://admin:Admin%40123@117.254.110.186:1057/Streaming/Channels/401"

    path4 = r"rtsp://admin:Admin%40123@117.254.110.186:1058/Streaming/Channels/1501"

    path5 = r"rtsp://admin:pass@123@117.254.110.186:1059/11/1"

    path6 = r"rtsp://admin:Admin%40123@117.254.110.186:1058/Streaming/Channels/901"

    path7 = r"rtsp://admin:Admin%40123@117.254.110.186:1058/Streaming/Channels/1601"

    path8 = r"rtsp://admin:Kcbng%402025@117.254.110.186:1056/Streaming/Channels/1201"

    path9 = r"rtsp://admin:Kcbng%402025@117.254.110.186:1056/Streaming/Channels/1301"

    path10 = r"rtsp://admin:Admin%40123@117.254.110.186:1057/Streaming/Channels/801"



    step = 5
    save_v = False

    processes = [

        multiprocessing.Process(target=get_canteen_reception_detection, args=(path1, step, save_v)),
        multiprocessing.Process(target=get_gf_obg_reception_detection, args=(path2, step, save_v)),
        multiprocessing.Process(target=get_gf_pharmacy_detection, args=(path3, step, save_v)),
        multiprocessing.Process(target=get_insurance_ip_billing_detection, args=(path4, step, save_v)),
        multiprocessing.Process(target=get_ip_billing_detection, args=(path5, step, save_v)),
        multiprocessing.Process(target=get_ivf_reception_detection, args=(path6, step, save_v)),
        multiprocessing.Process(target=get_pediatric_reception_detection, args=(path7, step, save_v)),
        multiprocessing.Process(target=get_pediatric_nursing_station_detection, args=(path8, step, save_v)),
        multiprocessing.Process(target=get_pediatric_pharmacy_detection, args=(path9, step, save_v)),
        multiprocessing.Process(target=get_sf_nursing_station_detection, args=(path10, step, save_v)),

    ]

    for p in processes:
        p.start()

    for p in processes:
        p.join()

    print("All scripts completed.")
