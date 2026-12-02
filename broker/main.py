"""ASGI entry point:  BROKER_DB=broker.db uvicorn broker.main:app"""
import os

from .api import create_app

app = create_app(os.environ.get("BROKER_DB", "broker.db"))
