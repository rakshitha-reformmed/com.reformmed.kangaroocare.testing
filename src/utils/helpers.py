from shapely.geometry import Point, Polygon
import datetime
import pytz
import ctypes
TIMEZONE = pytz.timezone('Asia/Kolkata')

# --- Helper Functions ---
def send_email_alert(message):
    print(f"EMAIL ALERT: {message}")

def in_region(point, region_polygon):
    return region_polygon.contains(Point(point))

def get_current_timestamp(custom_time=None, add_seconds=0, check=False):
    if custom_time is None:
        custom_time = datetime.datetime.now(TIMEZONE)
    elif custom_time.tzinfo is None:
        custom_time = TIMEZONE.localize(custom_time)  # Localize naive datetime

    # Add seconds if provided
    if add_seconds:
        custom_time += datetime.timedelta(seconds=add_seconds)
    if check:
        custom_time -= datetime.timedelta(seconds=15)

    custom_time = custom_time.replace(microsecond=0, tzinfo=None)

    return custom_time