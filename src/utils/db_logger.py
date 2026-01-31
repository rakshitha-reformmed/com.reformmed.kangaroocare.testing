from src.db.connection import engine, SessionLocal
from src.db.models import PharmacyLogCam, Base
from src.db.bootstrap import init_database



init_database()

class DBLogger:

    @staticmethod
    def get_pharmacy_cam101_db_table_log(data: dict):
        session = SessionLocal()
        try:
            log = PharmacyLogCam(
                observation_time=data.get("Observation_Time"),
                location=data.get("Location"),
                area=data.get("Area"),
                actor_visitor_id=data.get("Actor_Visitor_ID"),
                camera_name=data.get("Camera_Name"),
                event_type=data.get("Event_Type"),
                region=data.get("Region"),
                event_description=data.get("Event_Description")
            )
            session.add(log)
            session.commit()
        except Exception as e:
            session.rollback()
            print(f"[DB ERROR] {e}")
        finally:
            session.close()






