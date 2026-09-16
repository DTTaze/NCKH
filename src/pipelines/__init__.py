"""
Mô-đun chứa các pipeline thực thi dòng lệnh (CLI Pipelines).
"""

__all__ = ["run_motion_tracking"]


def __getattr__(name):
    if name == "run_motion_tracking":
        from .track_motion import run_motion_tracking
        return run_motion_tracking
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
