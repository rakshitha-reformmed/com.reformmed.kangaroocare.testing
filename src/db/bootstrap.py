from src.db.connection import engine
from src.db.models import Base

def init_database():
    try:
        print("Creating tables...")
        Base.metadata.create_all(bind=engine)
        print("Database tables created successfully.")
    except Exception as e:
        print(f"Error creating database tables: {e}")


# init_database()
