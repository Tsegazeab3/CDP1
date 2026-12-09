#!/usr/bin/env python3

import time
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleCommandAck,
)


class DualDroneController(Node):

    def __init__(self):
        super().__init__('dual_drone_controller')

        # ==========================================
        # DRONE 1 TOPICS
        # ==========================================

        self.d1_offboard_pub = self.create_publisher(
            OffboardControlMode,
            '/fmu/in/offboard_control_mode',
            10
        )

        self.d1_setpoint_pub = self.create_publisher(
            TrajectorySetpoint,
            '/fmu/in/trajectory_setpoint',
            10
        )

        self.d1_command_pub = self.create_publisher(
            VehicleCommand,
            '/fmu/in/vehicle_command_v1',
            10
        )

        # ==========================================
        # DRONE 2 TOPICS
        # ==========================================

        self.d2_offboard_pub = self.create_publisher(
            OffboardControlMode,
            '/uav_1/fmu/in/offboard_control_mode',
            10
        )

        self.d2_setpoint_pub = self.create_publisher(
            TrajectorySetpoint,
            '/uav_1/fmu/in/trajectory_setpoint',
            10
        )

        self.d2_command_pub = self.create_publisher(
            VehicleCommand,
            '/uav_1/fmu/in/vehicle_command_v1',
            10
        )

        # ==========================================
        # COMMAND ACKNOWLEDGEMENTS
        # ==========================================

        self.create_subscription(
            VehicleCommandAck,
            '/fmu/out/vehicle_command_ack_v2',
            self.d1_ack,
            qos_profile_sensor_data
        )

        self.create_subscription(
            VehicleCommandAck,
            '/uav_1/fmu/out/vehicle_command_ack_v2',
            self.d2_ack,
            qos_profile_sensor_data
        )

        # ==========================================
        # TARGET POSITIONS (NED COORDINATES)
        # ==========================================

        # North, East, Down
        # Negative Z means upward.

        self.d1_target = [0.0, 0.0, -2.0]
        self.d2_target = [0.0, 0.0, -4.0]

        # ==========================================
        # CONTROLLER STATE
        # ==========================================

        self.counter = 0

        self.offboard_requested = False
        self.arming_started = False

        self.d1_armed = False
        self.d2_armed = False

        self.d1_arm_attempts = 0
        self.d2_arm_attempts = 0

        self.last_offboard_time = 0.0
        self.last_arm_time = 0.0

        self.max_arm_attempts = 5
        self.retry_interval = 1.5

        # Timer runs at 20 Hz.
        self.timer = self.create_timer(
            0.05,
            self.control_loop
        )

        self.get_logger().info(
            'SkyMind dual-drone controller initialized.'
        )

        self.get_logger().info(
            'Drone 1 target: (0, 0, -2) metres'
        )

        self.get_logger().info(
            'Drone 2 target: (0, 0, -4) metres'
        )

    # ==============================================
    # TIMESTAMP
    # ==============================================

    def timestamp(self):
        return int(time.time() * 1_000_000)

    # ==============================================
    # SEND VEHICLE COMMAND
    # ==============================================

    def send_command(
        self,
        publisher,
        system_id,
        command,
        param1,
        param2=0.0
    ):

        msg = VehicleCommand()

        msg.timestamp = self.timestamp()

        msg.param1 = float(param1)
        msg.param2 = float(param2)

        msg.param3 = 0.0
        msg.param4 = 0.0
        msg.param5 = 0.0
        msg.param6 = 0.0
        msg.param7 = 0.0

        msg.command = command

        msg.target_system = system_id
        msg.target_component = 1

        msg.source_system = 1
        msg.source_component = 1

        msg.from_external = True

        publisher.publish(msg)

    # ==============================================
    # ACKNOWLEDGEMENT CALLBACKS
    # ==============================================

    def d1_ack(self, msg):
        self.handle_ack(1, msg)

    def d2_ack(self, msg):
        self.handle_ack(2, msg)

    def handle_ack(self, drone, msg):

        # 400 = ARM / DISARM command
        if msg.command != 400:
            return

        # 0 = Command accepted
        if msg.result == 0:

            if drone == 1 and not self.d1_armed:
                self.d1_armed = True

                self.get_logger().info(
                    'Drone 1 arm command accepted.'
                )

            elif drone == 2 and not self.d2_armed:
                self.d2_armed = True

                self.get_logger().info(
                    'Drone 2 arm command accepted.'
                )

        else:

            self.get_logger().warning(
                f'Drone {drone} arm command rejected. '
                f'Result: {msg.result}'
            )

    # ==============================================
    # PUBLISH OFFBOARD MODE AND POSITION SETPOINTS
    # ==============================================

    def publish_setpoints(self):

        # ------------------------------------------
        # DRONE 1 OFFBOARD CONTROL MODE
        # ------------------------------------------

        mode1 = OffboardControlMode()

        mode1.timestamp = self.timestamp()

        mode1.position = True
        mode1.velocity = False
        mode1.acceleration = False
        mode1.attitude = False
        mode1.body_rate = False

        self.d1_offboard_pub.publish(mode1)

        # ------------------------------------------
        # DRONE 1 POSITION SETPOINT
        # ------------------------------------------

        setpoint1 = TrajectorySetpoint()

        setpoint1.timestamp = self.timestamp()

        setpoint1.position = self.d1_target

        setpoint1.velocity = [math.nan, math.nan, math.nan]
        setpoint1.acceleration = [math.nan, math.nan, math.nan]
        setpoint1.jerk = [math.nan, math.nan, math.nan]

        setpoint1.yaw = 0.0
        setpoint1.yawspeed = math.nan

        self.d1_setpoint_pub.publish(setpoint1)

        # ------------------------------------------
        # DRONE 2 OFFBOARD CONTROL MODE
        # ------------------------------------------

        mode2 = OffboardControlMode()

        mode2.timestamp = self.timestamp()

        mode2.position = True
        mode2.velocity = False
        mode2.acceleration = False
        mode2.attitude = False
        mode2.body_rate = False

        self.d2_offboard_pub.publish(mode2)

        # ------------------------------------------
        # DRONE 2 POSITION SETPOINT
        # ------------------------------------------

        setpoint2 = TrajectorySetpoint()

        setpoint2.timestamp = self.timestamp()

        setpoint2.position = self.d2_target

        setpoint2.velocity = [math.nan, math.nan, math.nan]
        setpoint2.acceleration = [math.nan, math.nan, math.nan]
        setpoint2.jerk = [math.nan, math.nan, math.nan]

        setpoint2.yaw = 0.0
        setpoint2.yawspeed = math.nan

        self.d2_setpoint_pub.publish(setpoint2)

    # ==============================================
    # REQUEST OFFBOARD MODE
    # ==============================================

    def request_offboard(self):

        self.get_logger().info(
            'Requesting Offboard mode for both drones.'
        )

        # PX4 command 176 = DO_SET_MODE
        # param1 = 1: custom mode enabled
        # param2 = 6: Offboard mode

        self.send_command(
            self.d1_command_pub,
            1,
            176,
            1.0,
            6.0
        )

        self.send_command(
            self.d2_command_pub,
            2,
            176,
            1.0,
            6.0
        )

        self.offboard_requested = True

    # ==============================================
    # ARM DRONES
    # ==============================================

    def arm_drone_1(self):

        if self.d1_armed:
            return

        if self.d1_arm_attempts >= self.max_arm_attempts:
            return

        self.d1_arm_attempts += 1

        self.get_logger().info(
            f'Requesting Drone 1 arming '
            f'({self.d1_arm_attempts}/{self.max_arm_attempts}).'
        )

        # PX4 command 400 = ARM / DISARM
        # param1 = 1 means ARM

        self.send_command(
            self.d1_command_pub,
            1,
            400,
            1.0
        )

    def arm_drone_2(self):

        if self.d2_armed:
            return

        if self.d2_arm_attempts >= self.max_arm_attempts:
            return

        self.d2_arm_attempts += 1

        self.get_logger().info(
            f'Requesting Drone 2 arming '
            f'({self.d2_arm_attempts}/{self.max_arm_attempts}).'
        )

        self.send_command(
            self.d2_command_pub,
            2,
            400,
            1.0
        )

    # ==============================================
    # MAIN CONTROL LOOP
    # ==============================================

    def control_loop(self):

        self.counter += 1

        # Continuously send setpoints.
        self.publish_setpoints()

        # Wait 2 seconds before requesting Offboard.
        if self.counter == 40:

            self.request_offboard()

        # Wait another second before starting arming.
        if self.counter == 60:

            self.arming_started = True

            self.get_logger().info(
                'Starting automatic arming sequence.'
            )

        # Retry arming every 1.5 seconds.
        if self.arming_started:

            current_time = time.monotonic()

            if (
                current_time - self.last_arm_time
                >= self.retry_interval
            ):

                self.last_arm_time = current_time

                self.arm_drone_1()
                self.arm_drone_2()

        # Report if attempts are exhausted.
        if (
            self.d1_arm_attempts >= self.max_arm_attempts
            and not self.d1_armed
        ):

            self.get_logger().error(
                'Drone 1 did not confirm its arm command. '
                'Check PX4 status.'
            )

            self.d1_arm_attempts = self.max_arm_attempts + 1

        if (
            self.d2_arm_attempts >= self.max_arm_attempts
            and not self.d2_armed
        ):

            self.get_logger().error(
                'Drone 2 did not confirm its arm command. '
                'Check PX4 status.'
            )

            self.d2_arm_attempts = self.max_arm_attempts + 1


# ================================================
# MAIN PROGRAM
# ================================================

def main(args=None):

    rclpy.init(args=args)

    controller = DualDroneController()

    try:

        rclpy.spin(controller)

    except KeyboardInterrupt:

        controller.get_logger().info(
            'SkyMind controller stopped by user.'
        )

    finally:

        controller.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
