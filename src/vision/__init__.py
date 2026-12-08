"""vision package: one detector module per object."""

from src.vision.bow import BowDetector
from src.vision.football import FootballDetector
from src.vision.tennis_ball import TennisBallDetector


def build_detectors():
    """Return {label: detector} for all three objects."""
    detectors = [TennisBallDetector(), FootballDetector(), BowDetector()]
    return {d.label: d for d in detectors}
