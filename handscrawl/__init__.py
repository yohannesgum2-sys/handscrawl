"""Handscrawl: handwriting drawn stroke by stroke, never the same twice."""
from .hand import Hand
from .page import Document, Style

__version__ = "0.2.0"
__all__ = ["Document", "Hand", "Style"]
