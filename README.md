IMPORTANT PYTHON COMMANDS:

python -m scripts.demo_search

python -m scripts.test_ingestion

python -c "from app.database.database import engine; print(engine.url)"

python -c "from sqlalchemy import inspect; from app.database.database import engine; print(inspect(engine).get_table_names())"

python -c "from app.core.config import settings; print(settings.DATABASE_URL)"

python -m pytest 

python -m pytest tests/test_search_service.py -v 