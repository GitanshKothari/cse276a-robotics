import math
import numpy as np
import config
from localization import wrap_angle


def build_sweep_route():
    xmin, ymin, xmax, ymax = config.BOUNDS
    left, bottom = xmin + config.WALL_INSET, ymin + config.WALL_INSET
    right, top = xmax - config.WALL_INSET, ymax - config.WALL_INSET
    
    lane_count = math.ceil((top - bottom) / config.LANE_SPACING) + 1
    
    route = []
    
    for lane_index, y in enumerate(np.linspace(bottom, top, lane_count)):
        lane_endpoints = (left, right) if lane_index % 2 == 0 else (right, left)
        route.extend((x, float(y)) for x in lane_endpoints)

    del route[0]

    x, y = route[-1]
    inset = config.FINAL_WAYPOINT_INSET
    route[-1] = (min(max(x, xmin + inset), xmax - inset), min(y, ymax - inset))
    
    return np.array(route)


def wall_clearance(point):
    
    xmin, ymin, xmax, ymax = config.BOUNDS
    x, y = point[:2]
    
    return min(x - xmin, xmax - x, y - ymin, ymax - y)


def is_motion_safe(localizer, distance):
    
    x, y, yaw = localizer.pose
    end = (x + distance * math.cos(yaw), y + distance * math.sin(yaw))
    end_clearance = config.MIN_AXLE_CLEARANCE + (config.DRIVE_WALL_BUFFER if distance else 0.0)
    
    return (
        wall_clearance((x, y)) >= config.MIN_AXLE_CLEARANCE and wall_clearance(end) >= end_clearance
    )


class CoverageController:
    
    def __init__(self):
        self.route = build_sweep_route()
        self.waypoint_index = 0
        self.recovery_view_count = 0
        self.scan_step_count = 0
        self.scan_direction = 1.0
        self.waypoint_step_count = 0

    def next_action(self, localizer, now):
        if now >= config.MAX_RUN_SECONDS:
            return "timeout", 0.0, 0.0
        at_safe_pose = is_motion_safe(localizer, 0.0)
        
        if not at_safe_pose or not localizer.is_ready(now):
            if self.recovery_view_count < config.RECOVERY_VIEWS:
                self.recovery_view_count += 1
                return "reobserve", 0.0, 0.0
        
            if not at_safe_pose:
                return "boundary_stop", 0.0, 0.0
        
            if self.scan_step_count >= config.MAX_SCAN_STEPS:
                return "localization_failed", 0.0, 0.0
            self.scan_step_count += 1
            return "relocalize", 0.0, self.scan_direction * config.STEP_TURN
        
        while self.waypoint_index < len(self.route):
            waypoint_offset = self.route[self.waypoint_index] - localizer.pose[:2]
            distance = float(np.linalg.norm(waypoint_offset))
            if distance > config.POSITION_TOLERANCE:
                break
            self.waypoint_index += 1
            self.waypoint_step_count = 0
            self.recovery_view_count = 0
            self.scan_step_count = 0
        
        if self.waypoint_index == len(self.route):
            return "complete", 0.0, 0.0
        
        self.waypoint_step_count += 1
        
        if self.waypoint_step_count > 120:
            return "waypoint_failed", 0.0, 0.0
        waypoint = self.route[self.waypoint_index]
        segment_start = (
            self.route[self.waypoint_index - 1] if self.waypoint_index else config.START[:2]
        )
        segment = waypoint - segment_start
        segment_length = float(np.linalg.norm(segment))
        steering_offset = waypoint_offset
        
        if segment_length > config.STEERING_LOOKAHEAD:
            direction = segment / segment_length
            progress = np.clip(
                (localizer.pose[:2] - segment_start) @ direction, 0.0, segment_length
            )
            target = (
                segment_start
                + min(progress + config.STEERING_LOOKAHEAD, segment_length) * direction
            )
            steering_offset = target - localizer.pose[:2]
        heading_error = wrap_angle(
            math.atan2(steering_offset[1], steering_offset[0]) - localizer.pose[2]
        )
        
        if abs(heading_error) > config.HEADING_TOLERANCE:
            turn = float(np.clip(heading_error, -config.STEP_TURN, config.STEP_TURN))
            if is_motion_safe(localizer, 0.0):
                if not self.scan_step_count:
                    self.scan_direction = math.copysign(1.0, turn)
                return "turn", 0.0, turn
        else:
            step_distance = min(distance, config.STEP_DISTANCE)
            while True:
                if is_motion_safe(localizer, step_distance):
                    self.recovery_view_count = 0
                    self.scan_step_count = 0
                    return "sweep", step_distance, 0.0
                if step_distance <= config.MIN_STEP_DISTANCE:
                    break
                step_distance = max(config.MIN_STEP_DISTANCE, step_distance / 2)
        return "boundary_stop", 0.0, 0.0
