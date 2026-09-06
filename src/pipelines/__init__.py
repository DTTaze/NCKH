"""
Mô-đun chứa các pipeline thực thi dòng lệnh (CLI Pipelines).
"""

from .track_motion import run_motion_tracking

__all__ = ["run_motion_tracking"]
