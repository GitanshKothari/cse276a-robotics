import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float32MultiArray
from tf2_msgs.msg import TFMessage


import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import config
from coverage import (
    CoverageController,
    is_motion_safe,
    build_sweep_route,
)
from localization import PoseEstimator
from plot_run import plot_run

SOURCE_REPO = Path("/home/ubuntu/ros2_ws/src/cse276a-robotics")


def motion_command(distance, turn):
    if distance:
        return config.FORWARD_CMD, config.FORWARD_CMD, distance / config.FORWARD_SPEED
    duration = abs(turn) / (math.pi / 2) * (config.LEFT_90_S if turn > 0 else config.RIGHT_90_S)
    motor_command = config.LEFT_CMD if turn > 0 else -config.RIGHT_CMD
    return -motor_command, motor_command, duration


class RunRecorder:
    def __init__(self, folder):
        self.folder = folder
        self.has_poses = False
        folder.mkdir(parents=True, exist_ok=False)
        
        self.metadata = {
            "config": config.settings_snapshot(),
            "route": build_sweep_route().tolist(),
            "started": datetime.now().astimezone().isoformat(),
        }
        
        (folder / "settings.json").write_text(json.dumps(self.metadata, indent=2) + "\n")
        
        self.trajectory_file = (folder / "trajectory.csv").open("w", newline="")
        self.trajectory = csv.writer(self.trajectory_file)
        self.trajectory.writerow(
            [
                "time",
                "phase",
                "behavior",
                "waypoint",
                "x",
                "y",
                "yaw",
                "position_std",
                "heading_std",
                "distance",
                "turn",
            ]
        )
        
        self.observations_file = (folder / "observations.csv").open("w", newline="")
        self.observations = csv.writer(self.observations_file)
        
        self.observations.writerow(
            [
                "time",
                "tag",
                "forward",
                "left",
                "accepted",
                "prior_x",
                "prior_y",
                "prior_yaw",
            ]
        )

    def record(self, robot, controller, phase, behavior, distance=0.0, turn=0.0):
        pose_estimator = robot.localizer
        
        self.trajectory.writerow(
            [
                robot.now(),
                phase,
                behavior,
                controller.waypoint_index,
                *pose_estimator.pose,
                pose_estimator.position_standard_deviation(),
                pose_estimator.heading_standard_deviation(),
                distance,
                turn,
            ]
        )
        self.trajectory_file.flush()
        self.has_poses = True
        self.observations_file.flush()

    def record_observations(self, localizer, readings, now):
        prior = localizer.pose.copy()
        accepted = localizer.observe_batch(readings, now)
        
        for key, observation in readings.items():
            self.observations.writerow([now, key, *observation, int(key in accepted), *prior])
        self.observations_file.flush()

    def close(self, status, message):
        self.trajectory_file.close()
        self.observations_file.close()
        
        (self.folder / "result.json").write_text(
            json.dumps({"status": status, "message": message}, indent=2) + "\n"
        )


def detector_command(family, size):
    name = "hw5_" + family
    return [
        "ros2",
        "run",
        "apriltag_ros",
        "apriltag_node",
        "--ros-args",
        "-r",
        f"__node:={name}",
        "-r",
        f"detections:=/{name}/detections",
        "-p",
        f"family:={family}",
        "-p",
        f"size:={float(size)}",
        "-p",
        "image_transport:=compressed",
        "-p",
        "max_hamming:=1",
        "-p",
        "detector.threads:=2",
        "-p",
        "detector.decimate:=2.0",
        "-p",
        "pose_estimation_method:=pnp",
        "-r",
        "image_rect:=/camera/image_raw",
        "-r",
        "camera_info:=/camera/camera_info",
    ]


def start_hardware(folder, processes):
    commands = {
        "camera": [
            "ros2",
            "launch",
            "robot_vision_camera",
            "robot_vision_camera.launch.py",
            "image_rectify:=true",
        ],
    
    }
    
    commands["motor"] = [sys.executable, "-m", "robot.motor_control"]
    commands.update(
        {family: detector_command(family, size) for family, size in config.TAG_SIZES.items()}
    )
    
    environment = os.environ.copy()
    environment["PYTHONPATH"] = (
        str(SOURCE_REPO / "robot") + os.pathsep + environment.get("PYTHONPATH", "")
    )
    
    for name, command in commands.items():
        with (folder / f"{name}.log").open("w") as log:
            processes[name] = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                start_new_session=True,
            )


def stop_hardware(processes):
    for shutdown_signal in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        for process in processes.values():
            try:
                os.killpg(process.pid, shutdown_signal)
            except ProcessLookupError:
                pass
        time.sleep(0.4 if shutdown_signal == signal.SIGINT else 0.1)
    for process in processes.values():
        process.wait()


class Robot(Node):
    def __init__(self, recorder, processes):
        super().__init__("hw5_coverage")
        
        self.recorder = recorder
        self.processes = processes
        self.localizer = PoseEstimator()
        self.start_time = time.monotonic()
        self.publisher = self.create_publisher(Float32MultiArray, "/motor_commands", 10)
        
        self.create_subscription(
            TFMessage, "/tf", self.receive_tag_transforms, qos_profile_sensor_data
        )
        
        self.readings = {}
        self.observation_start_ns = None

    def now(self):
        return time.monotonic() - self.start_time

    def ensure_hardware_running(self):
        if not rclpy.ok() or self.now() > config.MAX_RUN_SECONDS:
            raise RuntimeError("ROS stopped or the time limit was reached.")
        
        for name, process in self.processes.items():
            if process.poll() is not None:
                raise RuntimeError(f"{name} exited; inspect {name}.log.")

    def publish_motor_command(self, left=0.0, right=0.0):
        self.publisher.publish(Float32MultiArray(data=[float(left), float(right)]))

    def stop(self):
        if rclpy.ok():
            for _ in range(4):
                self.publish_motor_command()
                time.sleep(0.03)

    def receive_tag_transforms(self, message):
        if self.observation_start_ns is None:
            return
        
        now_ns = self.get_clock().now().nanoseconds
        
        for transform in message.transforms:
            key = transform.child_frame_id
            timestamp_ns = transform.header.stamp.sec * 10**9 + transform.header.stamp.nanosec
            
            if (
                transform.header.frame_id != config.CAMERA_FRAME
                or key not in config.LANDMARKS
                or timestamp_ns < self.observation_start_ns
                or not 0 <= now_ns - timestamp_ns <= 500_000_000
            ):
                continue
            translation = transform.transform.translation
            
            if (
                math.isfinite(translation.x)
                and 0.15 < translation.z < 3.5
                and abs(translation.x) < translation.z
            ):
                self.readings.setdefault(key, {})[timestamp_ns] = (
                    translation.z,
                    -translation.x,
                )

    def hold_still(self, seconds):
        until = time.monotonic() + seconds
        
        while time.monotonic() < until:
            self.ensure_hardware_running()
            self.publish_motor_command()
            rclpy.spin_once(self, timeout_sec=0.025)

    def observe_tags(self):
        self.observation_start_ns = None
        self.hold_still(0.20)
        self.readings.clear()
        self.observation_start_ns = self.get_clock().now().nanoseconds
        self.hold_still(0.40)
        self.observation_start_ns = None
        readings = {
            key: np.median(list(samples.values()), axis=0)
            for key, samples in self.readings.items()
            if len(samples) >= 2
        }
        self.recorder.record_observations(self.localizer, readings, self.now())

    def move(self, distance, turn):
        left, right, duration = motion_command(distance, turn)
        
        if self.publisher.get_subscription_count() != 1:
            raise RuntimeError(
                "Need exactly one /motor_commands subscriber; stop duplicate motor nodes."
            )
        start = time.monotonic()
        
        try:
            while time.monotonic() - start < duration:
                self.ensure_hardware_running()
                self.publish_motor_command(left, right)
                time.sleep(min(0.025, max(0.0, start + duration - time.monotonic())))
        
        finally:
            elapsed = time.monotonic() - start
            if rclpy.ok():
                self.publish_motor_command()

        distance, turn = distance * elapsed / duration, turn * elapsed / duration
        
        self.localizer.predict(distance, turn)
        
        if elapsed > duration + 0.10:
            raise RuntimeError("Motor pulse timing overrun; stopped.")
        
        return distance, turn


def run_coverage(robot, recorder):
    controller = CoverageController()

    localizer = robot.localizer
    
    for _ in range(config.STARTUP_VIEWS):
        robot.observe_tags()
        recorder.record(robot, controller, "observe", "startup")
        if localizer.is_ready(robot.now()) and is_motion_safe(localizer, 0.0):
            break
    
    while True:
        behavior, distance, turn = controller.next_action(robot.localizer, robot.now())
    
        if behavior == "reobserve":
            robot.observe_tags()
            recorder.record(robot, controller, "observe", behavior)
            continue
    
        if not distance and not turn:
            robot.stop()
            recorder.record(robot, controller, "stop", behavior)
            return behavior
    
        distance, turn = robot.move(distance, turn)
        recorder.record(robot, controller, "motion", behavior, distance, turn)
    
        robot.observe_tags()
    
        recorder.record(robot, controller, "observe", behavior)


def main():
    from rclpy.signals import SignalHandlerOptions

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = Path("/home/ubuntu/hw5_runs") / timestamp
    recorder = RunRecorder(output)
    processes = {}
    status = "error"
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    robot = Robot(recorder, processes)
    
    try:
        start_hardware(output, processes)
        robot.hold_still(3.0)
        status = run_coverage(robot, recorder)
    
    except KeyboardInterrupt:
        status = "interrupted"
    
    finally:
        robot.stop()
        robot.destroy_node()
        stop_hardware(processes)
        
        if rclpy.ok():
            rclpy.shutdown()
        recorder.close(status, "")
    
    if recorder.has_poses:
        plot_run(output)
    
    print(status, output)
    
    return 0 if status == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
