import math

FORWARD_CMD = 0.20
FORWARD_SPEED = 0.230
LEFT_CMD = 0.35
LEFT_90_S = 0.82
RIGHT_CMD = 0.30
RIGHT_90_S = 1.00


BOUNDS = (0.0, 0.0, 3.0, 3.0)
START = (0.15, 0.15, 0.0)
ROBOT_RADIUS = 0.10
CAMERA_OFFSET = (0.11, 0.0)
CAMERA_YAW = 0.059
CAMERA_FRAME = "camera_frame"


TAG_SIZES = {"36h11": 0.165}


LANDMARKS = {
    "tag36h11:3": (0.62, 3.00),
    "tag36h11:13": (1.30, 3.00),
    "tag36h11:1": (2.38, 3.00),
    "tag36h11:8": (0.00, 0.74),
    "tag36h11:12": (0.00, 1.51),
    "tag36h11:4": (0.00, 2.27),
    "tag36h11:9": (0.49, 0.00),
    "tag36h11:11": (1.50, 0.00),
    "tag36h11:5": (2.43, 0.00),
    "tag36h11:0": (3.00, 0.57),
    "tag36h11:10": (3.00, 1.37),
    "tag36h11:7": (3.00, 2.38),
}


STEP_DISTANCE = 0.18
MIN_STEP_DISTANCE = 0.025
STEP_TURN = math.pi / 6
POSITION_TOLERANCE = 0.025
HEADING_TOLERANCE = 0.06
STEERING_LOOKAHEAD = 0.60

WALL_INSET = 0.12
FINAL_WAYPOINT_INSET = 0.27
MIN_AXLE_CLEARANCE = 0.10
DRIVE_WALL_BUFFER = 0.00
COVERAGE_RADIUS = 0.10
LANE_SPACING = 0.15
MAX_POSITION_STD = 0.05
MAX_HEADING_STD = 0.18
MAX_TAG_AGE = 12.0
MAX_BLIND_TIME = 4.0
STARTUP_VIEWS = 20
RECOVERY_VIEWS = 2
MAX_SCAN_STEPS = 12
MAX_RUN_SECONDS = 1200.0
GRID_SIZE = 0.025


def settings_snapshot():
    return {key: value for key, value in globals().items() if key.isupper()}
