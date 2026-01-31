import subprocess
import cv2
import numpy as np
import time
import threading
import sys

FFMPEG_PATH = r"C:\ffmpeg\bin\ffmpeg.exe"


def start_ffmpeg(input_stream):
    ffmpeg_cmd = [
        FFMPEG_PATH,
        "-loglevel", "verbose",  # Must be verbose to see the verification line

        # --- 1. Initialize Intel QSV Hardware Context ---
        "-init_hw_device", "qsv=hw",
        "-filter_hw_device", "hw",

        # --- 2. Decode using Intel HEVC (H.265) ---
        "-c:v", "hevc_qsv",

        # --- 3. Keep frames in GPU memory initially ---
        "-hwaccel", "qsv",
        "-hwaccel_output_format", "qsv",

        "-rtsp_transport", "tcp",
        "-fflags", "nobuffer",
        "-flags", "low_delay",

        "-i", input_stream,

        # --- 4. GPU Filter Chain (Format -> Download -> CPU) ---
        "-vf", "vpp_qsv=format=nv12,hwdownload,format=nv12,format=bgr24",

        "-an",
        "-f", "rawvideo",
        "-"
    ]

    print("⚡ Connecting to RTSP stream (Intel HEVC_QSV)...")
    return subprocess.Popen(
        ffmpeg_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE  # Capture logs to find verification line
    )


def reconnect(input_stream):
    print("❌ Stream Lost. Reconnecting in 3 seconds...")
    time.sleep(3)
    return start_ffmpeg(input_stream)


# --- Clean Helper to Print GPU Verification ---
def check_gpu_status(process):
    """
    Reads FFmpeg logs in the background.
    Prints the verification line ONCE, then silently drains logs to prevent freezing.
    """
    verified = False
    while True:
        line = process.stderr.readline()
        if not line: break  # Stream ended

        # Only check text if we haven't verified yet
        if not verified:
            line_str = line.decode('utf-8', errors='ignore').strip()
            if "Stream #0:0" in line_str and "->" in line_str:
                if "hevc_qsv" in line_str:
                    print(f"\n✅ VERIFIED: Stream is using INTEL QSV (Intel GPU)!")
                    print(f"   Line found: {line_str}\n")
                    verified = True  # Found it! Stop checking, just drain pipe now.


def run_name(window_name):
    input_stream = "rtsp://admin:Kcbng%402025@117.254.110.186:1055/Streaming/Channels/1501"

    print("🔍 Detecting stream resolution...")
    cap = cv2.VideoCapture(input_stream, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        print("Error: Could not open video source.")
        return

    out_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    out_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if out_w == 0 or out_h == 0:
        out_w, out_h = 1920, 1080

    print(f"✅ Resolution: {out_w}x{out_h}")

    # Start FFmpeg
    process = start_ffmpeg(input_stream)

    # Start the background log checker (Auto-closes when program ends)
    threading.Thread(target=check_gpu_status, args=(process,), daemon=True).start()

    print("🚀 Stream Running... Press Q to Quit")

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1000, 700)

    frame_size = out_w * out_h * 3

    while True:
        try:
            raw_frame = process.stdout.read(frame_size)

            if len(raw_frame) != frame_size:
                print("⚠️ Stream interrupted. Reconnecting...")
                process.kill()
                process = reconnect(input_stream)
                # Restart verification listener for the new process
                threading.Thread(target=check_gpu_status, args=(process,), daemon=True).start()
                continue

            frame = np.frombuffer(raw_frame, np.uint8).reshape((out_h, out_w, 3))

            cv2.imshow(window_name, frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        except Exception as e:
            print(f"Error: {e}")
            process.kill()
            process = reconnect(input_stream)

    process.kill()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_name("Intel GPU Stream")