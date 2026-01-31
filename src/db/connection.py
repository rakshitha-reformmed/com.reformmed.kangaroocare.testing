from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

DATABASE_URL = "mssql+pymssql://adminreformmedsql:cyaPC2fUnTKLL%24WSFog@34.93.104.137:1433/Reformmed_Prod"

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
