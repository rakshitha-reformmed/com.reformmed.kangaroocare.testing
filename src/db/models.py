# db/models.py
from sqlalchemy import Column, String, Integer, DateTime
from sqlalchemy.orm import declarative_base

Base = declarative_base()

class PharmacyLogCam(Base):
    __tablename__ = 'east_point_pharmacy'

    id = Column(Integer, primary_key=True, autoincrement=True)
    observation_time = Column(DateTime(timezone=True))
    location = Column(String(100))
    area = Column(String(100))
    actor_visitor_id = Column(String(100))
    camera_name = Column(String(100))
    event_type = Column(String(100))
    region = Column(String(100))
    event_description = Column(String(255))
