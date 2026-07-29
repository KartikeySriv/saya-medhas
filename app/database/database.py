"""SQLAlchemy database configuration and session management for PostgreSQL."""

import logging

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

from app.core.config import settings

logger = logging.getLogger(__name__)

# Create SQLAlchemy engine for PostgreSQL
engine = create_engine(settings.DATABASE_URL, echo=False)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create declarative base for ORM models
Base = declarative_base()


def create_tables():
    """Create all database tables.
    
    This function creates all tables defined in the ORM models.
    It should be called during application initialization.
    """
    logger.info("Creating tables...")
    Base.metadata.create_all(bind=engine)
    logger.info("Tables created successfully.")


def get_db():
    """Dependency injection for database sessions.
    
    Yields:
        Database session for use in request handlers.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
