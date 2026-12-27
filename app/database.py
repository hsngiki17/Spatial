"""Database connection: reads DATABASE_URL from .env and prepares sessions."""

import os

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

load_dotenv()  # Load .env values into the environment

DATABASE_URL = os.environ["DATABASE_URL"]

engine = create_engine(DATABASE_URL)      # Manages connections to PostgreSQL
SessionLocal = sessionmaker(bind=engine)  # Creates a session for each request


class Base(DeclarativeBase):
    """Parent class for all database tables."""
