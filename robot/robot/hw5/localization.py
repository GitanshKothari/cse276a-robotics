import math
import numpy as np
import config

QUARTER_TURN_MATRIX = np.array([[0.0, -1.0], [1.0, 0.0]])
OBSERVATION_GATE = 9.21
MIN_TAG_BASELINE = 0.40
MAX_POSE_CORRECTION = 0.30


def wrap_angle(angle):
    return math.remainder(angle, 2 * math.pi)


def rotation_matrix(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, -sine], [sine, cosine]])


def observation_variance(observation):
    return (0.025 * (1 + 0.15 * (observation @ observation))) ** 2


class PoseEstimator:
    
    def __init__(self):
        self.pose = np.array(config.START, dtype=float)
        self.covariance = np.diag([0.03**2, 0.03**2, 0.10**2])
        self.last_seen_times = {}

    def position_standard_deviation(self):
        return math.sqrt(max(0.0, np.linalg.eigvalsh(self.covariance[:2, :2])[-1]))

    def heading_standard_deviation(self):
        return math.sqrt(max(0.0, self.covariance[2, 2]))

    def recent_tags(self, now):
    
        return {
            tag: timestamp
            for tag, timestamp in self.last_seen_times.items()
            if now - timestamp <= config.MAX_TAG_AGE
        }

    def is_ready(self, now):
    
        recent = self.recent_tags(now)
        return (
            len(recent) >= 2
            and now - max(recent.values()) <= config.MAX_BLIND_TIME
            and self.position_standard_deviation() <= config.MAX_POSITION_STD
            and self.heading_standard_deviation() <= config.MAX_HEADING_STD
        )

    def predict(self, distance, turn):
      
        forward = rotation_matrix(self.pose[2])[:, 0]
        displacement = distance * forward
      
        motion_jacobian = np.eye(3)
        motion_jacobian[:2, 2] = QUARTER_TURN_MATRIX @ displacement
        motion_covariance = np.zeros((3, 3))
        motion_covariance[:2, :2] = (
            np.eye(2) * (0.001 + 0.04 * abs(distance) + 0.002 * abs(turn)) ** 2
        )
      
        motion_covariance[:2, :2] += np.outer(forward, forward) * (0.12 * abs(distance)) ** 2
        motion_covariance[2, 2] = (0.004 + 0.10 * abs(turn) + 0.03 * abs(distance)) ** 2
      
        self.pose[:2] += displacement
        self.pose[2] = wrap_angle(self.pose[2] + turn)
        self.covariance = motion_jacobian @ self.covariance @ motion_jacobian.T + motion_covariance

    def predict_observation(self, key, pose=None):
       
        pose = self.pose if pose is None else pose
        body_rotation = rotation_matrix(pose[2])
        camera_rotation = rotation_matrix(pose[2] + config.CAMERA_YAW)
       
        offset = np.asarray(config.CAMERA_OFFSET)
        expected = camera_rotation.T @ (
            np.asarray(config.LANDMARKS[key]) - pose[:2] - body_rotation @ offset
        )
       
        measurement_jacobian = np.zeros((2, 3))
        measurement_jacobian[:, :2] = -camera_rotation.T
        measurement_jacobian[:, 2] = (
            -QUARTER_TURN_MATRIX @ expected
            - camera_rotation.T @ body_rotation @ QUARTER_TURN_MATRIX @ offset
        )
       
        return expected, measurement_jacobian

    def observe_batch(self, readings, now):
       
        accepted = {
            key for key, observation in readings.items() if self.observe(key, observation, now)
        }

        if not accepted and self.fit_pose_from_tags(readings, now):
            return set(readings)
        return accepted

    def fit_pose_from_tags(self, readings, now):
        
        if len(readings) < 2:
            return False
        world = np.array([config.LANDMARKS[key] for key in readings])
        baselines = np.linalg.norm(world[:, None, :] - world[None, :, :], axis=2)
        if baselines.max() < MIN_TAG_BASELINE:
            return False
        
        camera_positions = np.array(list(readings.values()))
        world_mean = world.mean(axis=0)
        camera_mean = camera_positions.mean(axis=0)
        
        world_offsets = world - world_mean
        camera_offsets = camera_positions - camera_mean

        cross = (
            camera_offsets[:, 0] * world_offsets[:, 1] - camera_offsets[:, 1] * world_offsets[:, 0]
        )
        
        camera_yaw = math.atan2(cross.sum(), np.sum(camera_offsets * world_offsets))
        yaw = wrap_angle(camera_yaw - config.CAMERA_YAW)
        camera_xy = world_mean - rotation_matrix(camera_yaw) @ camera_mean
        axle = camera_xy - rotation_matrix(yaw) @ config.CAMERA_OFFSET
        
        if np.linalg.norm(axle - self.pose[:2]) > MAX_POSE_CORRECTION:
            return False

        pose = np.array([*axle, yaw])
        information = np.zeros((3, 3))
        
        for key, observation in readings.items():
            expected, measurement_jacobian = self.predict_observation(key, pose)
            residual = observation - expected
            variance = observation_variance(observation)
        
            if residual @ residual > OBSERVATION_GATE * variance:
                return False
        
            information += measurement_jacobian.T @ measurement_jacobian / variance

        covariance = np.linalg.inv(information)
        position_variance = float(np.linalg.eigvalsh(covariance[:2, :2])[-1])
        
        if (
            position_variance > config.MAX_POSITION_STD**2
            or covariance[2, 2] > config.MAX_HEADING_STD**2
        ):
        
            return False

        self.pose = pose
        self.covariance = covariance
        self.last_seen_times = dict.fromkeys(readings, now)
        
        return True

    def observe(self, key, observation, now):
        observation = np.asarray(observation, dtype=float)
        
        if (
            key not in config.LANDMARKS
            or observation.shape != (2,)
            or not np.isfinite(observation).all()
        ):
            return False
        
        expected, measurement_jacobian = self.predict_observation(key)
        observation_covariance = np.eye(2) * observation_variance(observation)
        residual = observation - expected
        innovation_covariance = (
            measurement_jacobian @ self.covariance @ measurement_jacobian.T + observation_covariance
        )
        
        if residual @ np.linalg.solve(innovation_covariance, residual) > OBSERVATION_GATE:
            return False
        
        kalman_gain = np.linalg.solve(
            innovation_covariance, measurement_jacobian @ self.covariance
        ).T
        self.pose += kalman_gain @ residual
        
        self.pose[2] = wrap_angle(self.pose[2])
        correction_matrix = np.eye(3) - kalman_gain @ measurement_jacobian
        
        self.covariance = (
            correction_matrix @ self.covariance @ correction_matrix.T
            + kalman_gain @ observation_covariance @ kalman_gain.T
        )
        
        self.covariance = (self.covariance + self.covariance.T) / 2
        self.last_seen_times[key] = now
        
        return True
