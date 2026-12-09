#!/usr/bin/env python3

"""
SKYMIND — TWO DRONE AUTONOMOUS CONTROLLER (V2)

Architecture:
    ROS 2 Jazzy
        |
        |---- Drone 1 PX4
        |
        |---- Drone 2 PX4

Main mission:
    1. Verify telemetry and preflight checks.
    2. Stream position setpoints.
    3. Enter Offboard mode and arm both drones.
    4. Take off to 2 metres.
    5. Follow intersecting routes.
    6. Predict potential collisions using CPA.
    7. Hold Drone 2 when necessary.
    8. Check predicted safety before resuming.
    9. Request autonomous landing.
    10. Verify both drones landed and disarmed.

IMPORTANT:
    A ROS controller cannot guarantee recovery from every
    communication or vehicle failure.

    If telemetry becomes stale during flight, this controller
    enters FAULT and stops publishing setpoints. PX4's
    configured Offboard-loss failsafe then becomes responsible
    for the vehicle response.

    Test in simulation before any physical flight.
"""

import math
import time

import rclpy
from rclpy.node import Node

from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
    HistoryPolicy,
)

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleCommandAck,
    VehicleLocalPosition,
    VehicleStatus,
    VehicleLandDetected,
)


class SkyMindController(Node):

    def __init__(self):

        super().__init__("skymind_controller_v2")

        # Mission authorization is disabled by default.
        self.declare_parameter("mission_enabled", False)

        # =================================================
        # 1. MISSION CONFIGURATION
        # =================================================

        # Control-loop frequency.
        self.RATE = 20.0
        self.DT = 1.0 / self.RATE

        # PX4 uses NED coordinates:
        # Negative Z means upward.
        self.TAKEOFF_ALTITUDE = -2.0

        # Desired horizontal route speed.
        self.ROUTE_SPEED = 0.5

        # Maximum distance the virtual target may lead
        # the drone's measured position along its route.
        self.MAX_TARGET_LEAD = 1.0

        # Collision prediction settings.
        self.CPA_DISTANCE = 3.5
        self.CPA_TIME_WINDOW = 5.0

        # Additional safety margin when resuming.
        self.RESUME_MARGIN = 0.5

        # Drone 2 must remain sufficiently separated
        # for this duration before it can resume.
        self.RELEASE_DISTANCE = 4.0
        self.RELEASE_DELAY = 2.5

        # Telemetry must be recent.
        self.MAX_TELEMETRY_AGE = 0.5

        # Expected PX4 system IDs.
        self.EXPECTED_SYSTEM_IDS = [1, 2]

        # =================================================
        # 2. SHARED COORDINATE SYSTEM
        # =================================================

        # Both drones use local NED coordinates.
        #
        # Drone 1 is the reference coordinate system.
        #
        # Drone 2 starts 3 metres East of Drone 1.
        # East is the Y axis in NED.

        self.offsets = [
            [0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
        ]

        # PX4 topic namespaces.
        self.prefixes = [
            "",
            "/uav_1",
        ]

        # =================================================
        # 3. QOS CONFIGURATION
        # =================================================

        # PX4 input publishers.
        self.publisher_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )

        # PX4 telemetry subscribers.
        self.telemetry_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )

        # =================================================
        # 4. VEHICLE STATE
        # =================================================

        self.positions = [None, None]
        self.statuses = [None, None]

        self.landed = [False, False]

        self.last_position_time = [0.0, 0.0]

        # Last acknowledged command information.
        self.last_ack = [None, None]

        # Publisher and subscriber storage.
        self.publishers = []
        self.subscriptions = []

        # Mission state machine.
        self.phase = "WAITING"

        self.phase_start = time.monotonic()

        # Takeoff references.
        self.takeoff_xy = [None, None]
        self.takeoff_stable_since = None

        # Route configuration.
        self.route_starts = [None, None]

        self.route_targets = [
            [6.0, 3.0, self.TAKEOFF_ALTITUDE],
            [6.0, 0.0, self.TAKEOFF_ALTITUDE],
        ]

        self.route_progress = [0.0, 0.0]
        self.route_lengths = [0.0, 0.0]

        self.route_finished = [False, False]

        # Collision avoidance state.
        self.drone2_holding = False
        self.hold_position = None
        self.clear_since = None

        # Command retry timers.
        self.last_offboard_request = [0.0, 0.0]
        self.last_arm_request = [0.0, 0.0]

        self.last_land_request = [0.0, 0.0]
        self.last_disarm_request = [0.0, 0.0]

        self.last_warning_time = 0.0

        # Fault information.
        self.fault_reason = None

        # =================================================
        # 5. CREATE PX4 INTERFACES
        # =================================================

        for i, prefix in enumerate(self.prefixes):

            # ---------------------------------------------
            # Publishers
            # ---------------------------------------------

            self.publishers.append({

                "offboard": self.create_publisher(
                    OffboardControlMode,
                    f"{prefix}/fmu/in/offboard_control_mode",
                    self.publisher_qos,
                ),

                "setpoint": self.create_publisher(
                    TrajectorySetpoint,
                    f"{prefix}/fmu/in/trajectory_setpoint",
                    self.publisher_qos,
                ),

                "command": self.create_publisher(
                    VehicleCommand,
                    f"{prefix}/fmu/in/vehicle_command",
                    self.publisher_qos,
                ),

            })

            # ---------------------------------------------
            # Position telemetry
            # ---------------------------------------------

            self.subscriptions.append(
                self.create_subscription(
                    VehicleLocalPosition,
                    f"{prefix}/fmu/out/vehicle_local_position_v1",
                    lambda msg, index=i:
                        self.position_callback(msg, index),
                    self.telemetry_qos,
                )
            )

            # ---------------------------------------------
            # Vehicle status
            # ---------------------------------------------

            self.subscriptions.append(
                self.create_subscription(
                    VehicleStatus,
                    f"{prefix}/fmu/out/vehicle_status_v5",
                    lambda msg, index=i:
                        self.status_callback(msg, index),
                    self.telemetry_qos,
                )
            )

            # ---------------------------------------------
            # Landing detection
            # ---------------------------------------------

            self.subscriptions.append(
                self.create_subscription(
                    VehicleLandDetected,
                    f"{prefix}/fmu/out/vehicle_land_detected",
                    lambda msg, index=i:
                        self.land_callback(msg, index),
                    self.telemetry_qos,
                )
            )

            # ---------------------------------------------
            # Command acknowledgements
            # ---------------------------------------------

            self.subscriptions.append(
                self.create_subscription(
                    VehicleCommandAck,
                    f"{prefix}/fmu/out/vehicle_command_ack_v2",
                    lambda msg, index=i:
                        self.ack_callback(msg, index),
                    self.telemetry_qos,
                )
            )

        # =================================================
        # 6. CONTROL TIMER
        # =================================================

        self.timer = self.create_timer(
            self.DT,
            self.control_loop,
        )

        # =================================================
        # 7. STARTUP MESSAGE
        # =================================================

        self.get_logger().info(
            "========================================"
        )

        self.get_logger().info(
            "       SKYMIND TWO-DRONE SYSTEM V2"
        )

        self.get_logger().info(
            "========================================"
        )

        self.get_logger().info(
            "Control frequency: 20 Hz"
        )

        self.get_logger().info(
            "Waiting for both drones' telemetry."
        )

    # =====================================================
    # 8. TELEMETRY CALLBACKS
    # =====================================================

    def position_callback(self, msg, index):

        self.positions[index] = msg

        self.last_position_time[index] = (
            time.monotonic()
        )

    def status_callback(self, msg, index):

        self.statuses[index] = msg

    def land_callback(self, msg, index):

        self.landed[index] = bool(msg.landed)

    def ack_callback(self, msg, index):

        self.last_ack[index] = {
            "command": msg.command,
            "result": msg.result,
            "time": time.monotonic(),
        }

        if (
            msg.result
            == VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED
        ):

            self.get_logger().info(
                f"Drone {index + 1}: "
                f"command {msg.command} accepted."
            )

        elif (
            msg.result
            == VehicleCommandAck.VEHICLE_CMD_RESULT_IN_PROGRESS
        ):

            self.get_logger().info(
                f"Drone {index + 1}: "
                f"command {msg.command} in progress."
            )

        else:

            self.get_logger().warning(
                f"Drone {index + 1}: "
                f"command {msg.command} "
                f"ACK result = {msg.result}."
            )

    # =====================================================
    # 9. TELEMETRY VALIDATION
    # =====================================================

    def telemetry_ready(self):

        for i in range(2):

            msg = self.positions[i]
            status = self.statuses[i]

            if msg is None or status is None:
                return False

            if not msg.xy_valid or not msg.z_valid:
                return False

            if (
                status.system_id
                != self.EXPECTED_SYSTEM_IDS[i]
            ):
                return False

            values = [
                msg.x, msg.y, msg.z,
                msg.vx, msg.vy, msg.vz,
            ]

            if not all(
                math.isfinite(value)
                for value in values
            ):
                return False

        return True

    def telemetry_fresh(self):

        now = time.monotonic()

        for timestamp in self.last_position_time:

            if timestamp <= 0.0:
                return False

            if (
                now - timestamp
                > self.MAX_TELEMETRY_AGE
            ):
                return False

        return True

    # =====================================================
    # 10. VEHICLE STATUS HELPERS
    # =====================================================

    def armed(self, i):

        status = self.statuses[i]

        return (
            status is not None
            and status.arming_state
            == VehicleStatus.ARMING_STATE_ARMED
        )

    def offboard(self, i):

        status = self.statuses[i]

        return (
            status is not None
            and status.nav_state
            == VehicleStatus.NAVIGATION_STATE_OFFBOARD
        )

    def preflight_passed(self):

        return all(
            status is not None
            and status.pre_flight_checks_pass
            for status in self.statuses
        )

    def check_failsafe(self):

        for i, status in enumerate(self.statuses):

            if status is not None and status.failsafe:

                self.enter_fault(
                    f"Drone {i + 1} reports PX4 failsafe."
                )

                return False

        return True

    # =====================================================
    # 11. SHARED COORDINATE SYSTEM
    # =====================================================

    def shared_position(self, i):

        msg = self.positions[i]
        offset = self.offsets[i]

        return [
            msg.x + offset[0],
            msg.y + offset[1],
            msg.z + offset[2],
        ]

    def shared_velocity(self, i):

        msg = self.positions[i]

        # Both vehicles have aligned NED axes.
        # Translation offsets do not affect velocity.

        return [
            msg.vx,
            msg.vy,
            msg.vz,
        ]

    def shared_to_local(self, i, position):

        offset = self.offsets[i]

        return [
            position[0] - offset[0],
            position[1] - offset[1],
            position[2] - offset[2],
        ]

    # =====================================================
    # 12. PX4 POSITION SETPOINT PUBLISHING
    # =====================================================

    def publish_setpoint(self, i, position):

        # ROS system time is used here.
        # PX4's uXRCE-DDS bridge converts timestamps
        # into PX4's internal time domain.

        timestamp = (
            self.get_clock().now().nanoseconds // 1000
        )

        # Select position-based Offboard control.
        mode = OffboardControlMode()

        mode.timestamp = timestamp

        mode.position = True
        mode.velocity = False
        mode.acceleration = False
        mode.attitude = False
        mode.body_rate = False

        # Position setpoint.
        setpoint = TrajectorySetpoint()

        setpoint.timestamp = timestamp

        setpoint.position = [
            float(position[0]),
            float(position[1]),
            float(position[2]),
        ]

        # NaN tells PX4 these fields are unused.
        setpoint.velocity = [float("nan")] * 3
        setpoint.acceleration = [float("nan")] * 3
        setpoint.jerk = [float("nan")] * 3

        setpoint.yaw = 0.0
        setpoint.yawspeed = float("nan")

        self.publishers[i]["offboard"].publish(mode)

        self.publishers[i]["setpoint"].publish(
            setpoint
        )

    # =====================================================
    # 13. PX4 VEHICLE COMMANDS
    # =====================================================

    def send_command(
        self,
        i,
        command,
        p1=0.0,
        p2=0.0,
    ):

        msg = VehicleCommand()

        msg.timestamp = (
            self.get_clock().now().nanoseconds // 1000
        )

        msg.param1 = float(p1)
        msg.param2 = float(p2)

        msg.param3 = 0.0
        msg.param4 = 0.0
        msg.param5 = 0.0
        msg.param6 = 0.0
        msg.param7 = 0.0

        msg.command = command

        msg.target_system = (
            self.EXPECTED_SYSTEM_IDS[i]
        )

        msg.target_component = 1

        msg.source_system = 255
        msg.source_component = 1

        msg.from_external = True

        self.publishers[i]["command"].publish(msg)

        self.get_logger().info(
            f"Drone {i + 1}: sent command {command}."
        )

    # =====================================================
    # 14. FAULT HANDLING
    # =====================================================

    def enter_fault(self, reason):

        if self.phase == "FAULT":
            return

        self.phase = "FAULT"
        self.fault_reason = reason

        self.get_logger().error(
            "========================================"
        )

        self.get_logger().error(
            "          SKYMIND FAULT"
        )

        self.get_logger().error(reason)

        self.get_logger().error(
            "Mission progression stopped."
        )

        self.get_logger().error(
            "Check PX4 vehicle states and failsafe."
        )

        self.get_logger().error(
            "========================================"
        )

        # We intentionally do not invent a landing
        # command using stale position information.
        #
        # Setpoints will stop.
        # PX4's configured Offboard-loss behavior
        # must handle the vehicle response.

    # =====================================================
    # 15. INITIAL TAKEOFF SEQUENCE
    # =====================================================

    def begin_takeoff(self):

        if not self.preflight_passed():

            self.get_logger().warning(
                "Waiting for both preflight checks."
            )

            return

        self.get_logger().info(
            "Both drones passed preflight checks."
        )

        self.phase = "PRESTREAM"

        self.phase_start = time.monotonic()

    def prestream(self):

        # Continuously publish current position
        # before requesting Offboard mode.

        for i in range(2):

            current = [
                self.positions[i].x,
                self.positions[i].y,
                self.positions[i].z,
            ]

            self.publish_setpoint(i, current)

        now = time.monotonic()

        # PX4 requires a continuous stream of setpoints
        # before Offboard mode can be activated.

        if now - self.phase_start < 2.0:
            return

        for i in range(2):

            # Request Offboard mode.
            #
            # VEHICLE_CMD_DO_SET_MODE = 176
            # param1 = 1: custom mode
            # param2 = 6: PX4 Offboard mode

            if (
                not self.offboard(i)
                and now - self.last_offboard_request[i] > 2.0
            ):

                self.send_command(
                    i,
                    176,
                    1.0,
                    6.0,
                )

                self.last_offboard_request[i] = now

            # Arm only after Offboard is confirmed.

            if (
                self.offboard(i)
                and not self.armed(i)
                and now - self.last_arm_request[i] > 2.0
            ):

                # VEHICLE_CMD_COMPONENT_ARM_DISARM = 400
                # param1 = 1 means arm.

                self.send_command(
                    i,
                    400,
                    1.0,
                )

                self.last_arm_request[i] = now

        if all(
            self.offboard(i) and self.armed(i)
            for i in range(2)
        ):

            self.get_logger().info(
                "Both drones armed in Offboard mode."
            )

            self.takeoff_xy = [
                [
                    self.positions[i].x,
                    self.positions[i].y,
                ]
                for i in range(2)
            ]

            self.phase = "TAKEOFF"

            self.phase_start = now

            self.takeoff_stable_since = None

    # =====================================================
    # 16. TAKEOFF CONTROL
    # =====================================================

    def takeoff(self):

        reached = True

        for i in range(2):

            target = [
                self.takeoff_xy[i][0],
                self.takeoff_xy[i][1],
                self.TAKEOFF_ALTITUDE,
            ]

            self.publish_setpoint(i, target)

            altitude_error = abs(
                self.positions[i].z
                - self.TAKEOFF_ALTITUDE
            )

            vertical_speed = abs(
                self.positions[i].vz
            )

            # Both altitude and vertical speed
            # must be within acceptable limits.

            if (
                altitude_error > 0.20
                or vertical_speed > 0.30
            ):

                reached = False

        now = time.monotonic()

        if reached:

            if self.takeoff_stable_since is None:

                self.takeoff_stable_since = now

            elif (
                now - self.takeoff_stable_since >= 1.0
            ):

                self.initialize_routes()

        else:

            self.takeoff_stable_since = None

    # =====================================================
    # 17. ROUTE INITIALIZATION
    # =====================================================

    def initialize_routes(self):

        self.get_logger().info(
            "Both drones reached takeoff altitude."
        )

        for i in range(2):

            self.route_starts[i] = (
                self.shared_position(i)
            )

            start = self.route_starts[i]
            target = self.route_targets[i]

            dx = target[0] - start[0]
            dy = target[1] - start[1]

            self.route_lengths[i] = math.sqrt(
                dx * dx + dy * dy
            )

            self.route_progress[i] = 0.0

            self.route_finished[i] = False

        self.phase = "ROUTE"

        self.phase_start = time.monotonic()

        self.get_logger().info(
            "Crossing routes activated."
        )

    # =====================================================
    # 18. DISTANCE AND CPA MATHEMATICS
    # =====================================================

    @staticmethod
    def distance_3d(p1, p2):

        return math.sqrt(
            sum(
                (p1[k] - p2[k]) ** 2
                for k in range(3)
            )
        )

    def predict_minimum_separation(
        self,
        p1,
        p2,
        v1,
        v2,
        horizon,
    ):

        # Relative position.
        r = [
            p1[k] - p2[k]
            for k in range(3)
        ]

        # Relative velocity.
        v = [
            v1[k] - v2[k]
            for k in range(3)
        ]

        vv = sum(
            value * value
            for value in v
        )

        # If relative velocity is almost zero,
        # predicted separation remains approximately
        # equal to current separation.

        if vv < 0.01:

            return (
                0.0,
                self.distance_3d(p1, p2),
            )

        rv = sum(
            r[k] * v[k]
            for k in range(3)
        )

        # Time of closest approach.
        t_cpa = -rv / vv

        # Restrict prediction to the future horizon.
        t_cpa = max(
            0.0,
            min(t_cpa, horizon),
        )

        closest = [
            r[k] + v[k] * t_cpa
            for k in range(3)
        ]

        distance = math.sqrt(
            sum(
                value * value
                for value in closest
            )
        )

        return t_cpa, distance

    def calculate_cpa(self):

        p1 = self.shared_position(0)
        p2 = self.shared_position(1)

        v1 = self.shared_velocity(0)
        v2 = self.shared_velocity(1)

        return self.predict_minimum_separation(
            p1,
            p2,
            v1,
            v2,
            self.CPA_TIME_WINDOW,
        )

    # =====================================================
    # 19. ROUTE GEOMETRY
    # =====================================================

    def route_direction(self, i):

        start = self.route_starts[i]
        target = self.route_targets[i]

        length = self.route_lengths[i]

        if length < 0.001:

            return [0.0, 0.0, 0.0]

        return [
            (target[0] - start[0]) / length,
            (target[1] - start[1]) / length,
            0.0,
        ]

    def measured_route_progress(self, i):

        # Project the measured position onto the route.
        #
        # This estimates how far the aircraft has
        # actually travelled along its intended path.

        position = self.shared_position(i)

        start = self.route_starts[i]

        direction = self.route_direction(i)

        displacement = [
            position[k] - start[k]
            for k in range(3)
        ]

        progress = sum(
            displacement[k] * direction[k]
            for k in range(3)
        )

        return max(
            0.0,
            min(
                progress,
                self.route_lengths[i],
            ),
        )

    def route_position(self, i):

        start = self.route_starts[i]
        target = self.route_targets[i]

        length = self.route_lengths[i]

        if length < 0.001:

            return target[:]

        progress = min(
            self.route_progress[i] / length,
            1.0,
        )

        return [
            start[k]
            + (target[k] - start[k]) * progress
            for k in range(3)
        ]

    # =====================================================
    # 20. PREDICT SAFETY BEFORE DRONE 2 RESUMES
    # =====================================================

    def safe_to_resume(self):

        p1 = self.shared_position(0)
        p2 = self.shared_position(1)

        v1 = self.shared_velocity(0)

        # Estimate Drone 2's intended velocity
        # along its route after resuming.

        direction = self.route_direction(1)

        v2_expected = [
            direction[k] * self.ROUTE_SPEED
            for k in range(3)
        ]

        _, predicted_distance = (
            self.predict_minimum_separation(
                p1,
                p2,
                v1,
                v2_expected,
                self.CPA_TIME_WINDOW,
            )
        )

        return (
            predicted_distance
            >= self.CPA_DISTANCE + self.RESUME_MARGIN
        )

    # =====================================================
    # 21. COLLISION AVOIDANCE
    # =====================================================

    def update_collision_state(self):

        now = time.monotonic()

        p1 = self.shared_position(0)
        p2 = self.shared_position(1)

        current_separation = self.distance_3d(
            p1,
            p2,
        )

        t_cpa, d_cpa = self.calculate_cpa()

        # Trigger a hold if current separation is
        # already too small or predicted separation
        # falls below the CPA threshold.

        collision_predicted = (
            current_separation < self.CPA_DISTANCE
            or d_cpa < self.CPA_DISTANCE
        )

        if (
            not self.drone2_holding
            and collision_predicted
        ):

            self.drone2_holding = True

            self.clear_since = None

            # Store the actual shared position.
            self.hold_position = p2[:]

            self.get_logger().warning(
                f"COLLISION WARNING: "
                f"current separation "
                f"{current_separation:.2f} m. "
                f"Predicted CPA {d_cpa:.2f} m "
                f"in {t_cpa:.2f} s. "
                f"Drone 2 holding."
            )

        # ---------------------------------------------
        # Check whether Drone 2 can resume.
        # ---------------------------------------------

        if self.drone2_holding:

            separated = (
                current_separation
                > self.RELEASE_DISTANCE
            )

            predicted_safe = self.safe_to_resume()

            if separated and predicted_safe:

                if self.clear_since is None:

                    self.clear_since = now

                elif (
                    now - self.clear_since
                    >= self.RELEASE_DELAY
                ):

                    self.drone2_holding = False

                    self.clear_since = None
                    self.hold_position = None

                    self.get_logger().info(
                        "Separation and predicted CPA "
                        "are safe. Drone 2 resuming."
                    )

            else:

                self.clear_since = None

    # =====================================================
    # 22. ROUTE CONTROL
    # =====================================================

    def route_control(self):

        self.update_collision_state()

        # ---------------------------------------------
        # Generate setpoints for both drones.
        # ---------------------------------------------

        for i in range(2):

            # Drone 2 remains stationary while holding.
            if i == 1 and self.drone2_holding:

                local_hold = self.shared_to_local(
                    1,
                    self.hold_position,
                )

                self.publish_setpoint(
                    1,
                    local_hold,
                )

                continue

            if not self.route_finished[i]:

                # Actual distance travelled by the drone.
                actual_progress = (
                    self.measured_route_progress(i)
                )

                # Advance the virtual target at the
                # requested speed, but never allow it
                # to lead the aircraft by more than
                # MAX_TARGET_LEAD.

                proposed_progress = (
                    self.route_progress[i]
                    + self.ROUTE_SPEED * self.DT
                )

                maximum_allowed = min(
                    self.route_lengths[i],
                    actual_progress + self.MAX_TARGET_LEAD,
                )

                self.route_progress[i] = min(
                    proposed_progress,
                    maximum_allowed,
                )

                # Determine whether the drone has
                # physically reached the destination.

                current = self.shared_position(i)

                destination_distance = (
                    self.distance_3d(
                        current,
                        self.route_targets[i],
                    )
                )

                speed = math.sqrt(
                    sum(
                        value * value
                        for value in self.shared_velocity(i)
                    )
                )

                if (
                    destination_distance < 0.35
                    and speed < 0.35
                ):

                    self.route_finished[i] = True

                    self.route_progress[i] = (
                        self.route_lengths[i]
                    )

                    self.get_logger().info(
                        f"Drone {i + 1} "
                        f"destination reached."
                    )

            # Calculate the virtual target.
            shared_target = self.route_position(i)

            # Convert shared coordinates into
            # the drone's local PX4 coordinates.
            local_target = self.shared_to_local(
                i,
                shared_target,
            )

            self.publish_setpoint(
                i,
                local_target,
            )

        # ---------------------------------------------
        # Mission completion.
        # ---------------------------------------------

        if (
            all(self.route_finished)
            and not self.drone2_holding
        ):

            self.get_logger().info(
                "Both routes completed."
            )

            self.phase = "LANDING"

            self.phase_start = time.monotonic()

    # =====================================================
    # 23. AUTONOMOUS LANDING
    # =====================================================

    def landing(self):

        now = time.monotonic()

        for i in range(2):

            # If already landed, request disarming.
            if self.landed[i]:

                if self.armed(i):

                    if (
                        now - self.last_disarm_request[i]
                        > 2.0
                    ):

                        # VEHICLE_CMD_COMPONENT_ARM_DISARM
                        # param1 = 0 means disarm.

                        self.send_command(
                            i,
                            400,
                            0.0,
                        )

                        self.last_disarm_request[i] = now

                continue

            # If PX4 has not entered Auto Land,
            # request autonomous landing.
            #
            # VEHICLE_CMD_NAV_LAND = 21

            status = self.statuses[i]

            auto_land = (
                status is not None
                and status.nav_state
                == VehicleStatus.NAVIGATION_STATE_AUTO_LAND
            )

            if not auto_land:

                if (
                    now - self.last_land_request[i]
                    > 3.0
                ):

                    self.send_command(
                        i,
                        21,
                    )

                    self.last_land_request[i] = now

        # Mission is complete only after both vehicles
        # report landed and disarmed.

        if all(
            self.landed[i] and not self.armed(i)
            for i in range(2)
        ):

            self.phase = "COMPLETE"

            self.get_logger().info(
                "========================================"
            )

            self.get_logger().info(
                "        SKYMIND MISSION COMPLETE"
            )

            self.get_logger().info(
                " Both drones landed and disarmed."
            )

            self.get_logger().info(
                "========================================"
            )

    # =====================================================
    # 24. VEHICLE STATE SAFETY CHECKS
    # =====================================================

    def check_vehicle_states(self):

        # After takeoff, both vehicles must remain
        # armed and in Offboard during route control.

        if self.phase in [
            "TAKEOFF",
            "ROUTE",
        ]:

            for i in range(2):

                if not self.armed(i):

                    self.enter_fault(
                        f"Drone {i + 1} unexpectedly disarmed."
                    )

                    return False

                if not self.offboard(i):

                    self.enter_fault(
                        f"Drone {i + 1} unexpectedly left Offboard."
                    )

                    return False

        return True

    # =====================================================
    # 25. MAIN CONTROL LOOP
    # =====================================================

    def control_loop(self):

        # Do nothing after a fault or completed mission.
        if self.phase in [
            "FAULT",
            "COMPLETE",
        ]:

            return

        # ---------------------------------------------
        # WAITING
        # ---------------------------------------------

        if self.phase == "WAITING":

            if not self.telemetry_ready():
                return

            if not self.telemetry_fresh():
                return

            if not self.check_failsafe():
                return

            # Wait for explicit operator authorization.
            if not self.get_parameter("mission_enabled").value:
                now = time.monotonic()

                if now - self.last_warning_time > 5.0:
                    self.get_logger().info(
                        "Telemetry ready. Mission disabled; "
                        "waiting for operator authorization."
                    )
                    self.last_warning_time = now

                return

            self.begin_takeoff()

            return

        # ---------------------------------------------
        # Telemetry monitoring
        # ---------------------------------------------

        if not self.telemetry_fresh():

            now = time.monotonic()

            if (
                now - self.last_warning_time
                > 2.0
            ):

                self.get_logger().error(
                    "Telemetry stale. "
                    "Entering FAULT state."
                )

                self.last_warning_time = now

            self.enter_fault(
                "One or both position telemetry streams "
                "became stale."
            )

            return

        # ---------------------------------------------
        # PX4 failsafe monitoring
        # ---------------------------------------------

        if not self.check_failsafe():
            return

        # ---------------------------------------------
        # Vehicle state monitoring
        # ---------------------------------------------

        if not self.check_vehicle_states():
            return

        # ---------------------------------------------
        # Mission phases
        # ---------------------------------------------

        if self.phase == "PRESTREAM":

            self.prestream()

        elif self.phase == "TAKEOFF":

            self.takeoff()

        elif self.phase == "ROUTE":

            self.route_control()

        elif self.phase == "LANDING":

            self.landing()


# =========================================================
# 26. PROGRAM ENTRY POINT
# =========================================================

def main(args=None):

    rclpy.init(args=args)

    controller = SkyMindController()

    try:

        rclpy.spin(controller)

    except KeyboardInterrupt:

        controller.get_logger().warning(
            "Keyboard interrupt received."
        )

        controller.get_logger().warning(
            "Check both PX4 vehicle states."
        )

    finally:

        controller.destroy_node()

        rclpy.shutdown()


if __name__ == "__main__":

    main()
