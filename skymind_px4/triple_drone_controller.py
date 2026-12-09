#!/usr/bin/env python3

import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleGlobalPosition,
    VehicleLocalPosition,
    VehicleStatus,
    VehicleLandDetected,
)


# ============================================================
# SKY MIND CONFIGURATION
# ============================================================

RATE = 20.0
PERIOD = 1.0 / RATE

TAKEOFF_HEIGHT = 5.0
WAYPOINT_TOLERANCE = 1.2

CPA_HORIZON = 5.0
SAFE_DISTANCE = 3.5
RELEASE_DISTANCE = 4.5
MIN_HOLD_TIME = 2.5

EARTH_RADIUS = 6378137.0

DRONES = [
    {
        "name": "UAV 1",
        "namespace": "",
        "system_id": 1,
        "route": [(-12.0, -8.0), (12.0, 8.0)],
    },
    {
        "name": "UAV 2",
        "namespace": "/uav_1",
        "system_id": 2,
        "route": [(12.0, -8.0), (-12.0, 8.0)],
    },
    {
        "name": "UAV 3",
        "namespace": "/uav_2",
        "system_id": 3,
        "route": [(0.0, 12.0), (0.0, -12.0)],
    },
]


def topic(namespace, name):
    return f"{namespace}/fmu/{name}" if namespace else f"/fmu/{name}"


# ============================================================
# SKY MIND CONTROLLER
# ============================================================

class SkyMindController(Node):

    def __init__(self):
        super().__init__("skymind_triple_drone_controller")

        self.drones = []

        self.phase = "WAITING_FOR_DATA"
        self.phase_started = time.monotonic()
        self.last_command_time = 0.0
        self.last_report_time = 0.0

        self.anchor_lat = None
        self.anchor_lon = None
        self.target_altitude = None

        self.holds = {}
        self.mission_index = [0, 0, 0]

        self.takeoff_targets = [None, None, None]
        self.current_targets = [None, None, None]

        for config in DRONES:
            self.create_drone(config)

        self.timer = self.create_timer(PERIOD, self.control_loop)

        self.get_logger().info("======================================")
        self.get_logger().info("       SKY MIND CONTROLLER")
        self.get_logger().info("======================================")
        self.get_logger().info("Three-drone coordination initialized.")
        self.get_logger().info("Waiting for telemetry from all drones.")

    # --------------------------------------------------------
    # CREATE DRONE COMMUNICATION
    # --------------------------------------------------------

    def create_drone(self, config):

        ns = config["namespace"]

        drone = {
            **config,
            "status": None,
            "land": None,
            "local": None,
            "global": None,
            "offboard_pub": None,
            "setpoint_pub": None,
            "command_pub": None,
        }

        drone["offboard_pub"] = self.create_publisher(
            OffboardControlMode,
            topic(ns, "in/offboard_control_mode"),
            10,
        )

        drone["setpoint_pub"] = self.create_publisher(
            TrajectorySetpoint,
            topic(ns, "in/trajectory_setpoint"),
            10,
        )

        drone["command_pub"] = self.create_publisher(
            VehicleCommand,
            topic(ns, "in/vehicle_command_v1"),
            10,
        )

        self.create_subscription(
            VehicleStatus,
            topic(ns, "out/vehicle_status_v5"),
            lambda msg, d=drone: self.status_callback(d, msg),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            VehicleLandDetected,
            topic(ns, "out/vehicle_land_detected"),
            lambda msg, d=drone: self.land_callback(d, msg),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            VehicleLocalPosition,
            topic(ns, "out/vehicle_local_position_v1"),
            lambda msg, d=drone: self.local_callback(d, msg),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            VehicleGlobalPosition,
            topic(ns, "out/vehicle_global_position"),
            lambda msg, d=drone: self.global_callback(d, msg),
            qos_profile_sensor_data,
        )

        self.drones.append(drone)

    # --------------------------------------------------------
    # TELEMETRY CALLBACKS
    # --------------------------------------------------------

    def status_callback(self, drone, msg):
        drone["status"] = msg

    def land_callback(self, drone, msg):
        drone["land"] = msg

    def local_callback(self, drone, msg):
        drone["local"] = msg

    def global_callback(self, drone, msg):
        drone["global"] = msg

    # --------------------------------------------------------
    # COMMAND TRANSMISSION
    # --------------------------------------------------------

    def send_command(self, drone, command, p1=0.0, p2=0.0):

        msg = VehicleCommand()

        msg.timestamp = int(time.time() * 1_000_000)

        msg.command = command

        msg.param1 = float(p1)
        msg.param2 = float(p2)
        msg.param3 = 0.0
        msg.param4 = 0.0
        msg.param5 = 0.0
        msg.param6 = 0.0
        msg.param7 = 0.0

        msg.target_system = drone["system_id"]
        msg.target_component = 1

        msg.source_system = 1
        msg.source_component = 1

        msg.confirmation = 0
        msg.from_external = True

        drone["command_pub"].publish(msg)

    # --------------------------------------------------------
    # OFFBOARD SETPOINTS
    # --------------------------------------------------------

    def publish_setpoint(self, drone, north, east, down):

        now_us = int(time.time() * 1_000_000)

        mode = OffboardControlMode()
        mode.timestamp = now_us
        mode.position = True
        mode.velocity = False
        mode.acceleration = False
        mode.attitude = False
        mode.body_rate = False

        drone["offboard_pub"].publish(mode)

        sp = TrajectorySetpoint()
        sp.timestamp = now_us

        sp.position = [
            float(north),
            float(east),
            float(down),
        ]

        sp.velocity = [math.nan, math.nan, math.nan]
        sp.acceleration = [math.nan, math.nan, math.nan]
        sp.jerk = [math.nan, math.nan, math.nan]

        sp.yaw = math.nan
        sp.yawspeed = math.nan

        drone["setpoint_pub"].publish(sp)

    # --------------------------------------------------------
    # GPS / SHARED COORDINATE CONVERSION
    # --------------------------------------------------------

    def gps_to_enu(self, gps):

        lat0 = math.radians(self.anchor_lat)
        lat = math.radians(gps.lat)
        lon = math.radians(gps.lon)
        lon0 = math.radians(self.anchor_lon)

        north = EARTH_RADIUS * (lat - lat0)
        east = EARTH_RADIUS * math.cos(lat0) * (lon - lon0)

        return east, north

    def enu_to_ned(self, drone, east, north, altitude):

        local = drone["local"]

        ref_lat = math.radians(local.ref_lat)
        ref_lon = math.radians(local.ref_lon)

        target_lat = math.radians(
            self.anchor_lat + math.degrees(north / EARTH_RADIUS)
        )

        target_lon = math.radians(
            self.anchor_lon
            + math.degrees(
                east / (EARTH_RADIUS * math.cos(math.radians(self.anchor_lat)))
            )
        )

        north_ned = EARTH_RADIUS * (target_lat - ref_lat)
        east_ned = (
            EARTH_RADIUS
            * math.cos(ref_lat)
            * (target_lon - ref_lon)
        )

        down_ned = local.ref_alt - altitude

        return north_ned, east_ned, down_ned

    def current_enu(self, drone):

        gps = drone["global"]
        return self.gps_to_enu(gps)

    # --------------------------------------------------------
    # DATA AND PREFLIGHT CHECKS
    # --------------------------------------------------------

    def telemetry_ready(self):

        for d in self.drones:

            if (
                d["status"] is None
                or d["land"] is None
                or d["local"] is None
                or d["global"] is None
            ):
                return False

            if not d["global"].lat_lon_valid:
                return False

            if not d["global"].alt_valid:
                return False

            if not d["local"].xy_valid:
                return False

            if not d["local"].z_valid:
                return False

        return True

    def preflight_ready(self):

        for d in self.drones:

            status = d["status"]

            if not status.pre_flight_checks_pass:
                return False

            if status.failsafe:
                return False

        return True

    def all_offboard(self):

        return all(
            d["status"].nav_state == 14
            for d in self.drones
        )

    def all_armed(self):

        return all(
            d["status"].arming_state == 2
            for d in self.drones
        )

    # --------------------------------------------------------
    # CPA COLLISION PREDICTION
    # --------------------------------------------------------

    def predict_conflicts(self):

        conflicts = []

        for i in range(3):

            for j in range(i + 1, 3):

                a = self.drones[i]
                b = self.drones[j]

                pa = self.current_enu(a)
                pb = self.current_enu(b)

                la = a["local"]
                lb = b["local"]

                # Shared ENU velocity:
                # local vx = north, local vy = east

                re = pa[0] - pb[0]
                rn = pa[1] - pb[1]

                ve = la.vy - lb.vy
                vn = la.vx - lb.vx

                relative_speed_squared = ve * ve + vn * vn

                if relative_speed_squared < 0.01:
                    continue

                t_closest = -(
                    re * ve + rn * vn
                ) / relative_speed_squared

                if t_closest < 0.0 or t_closest > CPA_HORIZON:
                    continue

                closest_e = re + ve * t_closest
                closest_n = rn + vn * t_closest

                closest_distance = math.sqrt(
                    closest_e * closest_e
                    + closest_n * closest_n
                )

                if closest_distance < SAFE_DISTANCE:

                    conflicts.append(
                        (i, j, t_closest, closest_distance)
                    )

        return conflicts

    def update_holds(self):

        now = time.monotonic()

        # Check existing holds first.

        for drone_id in list(self.holds.keys()):

            held = self.drones[drone_id]

            hold = self.holds[drone_id]

            other_positions = [
                self.current_enu(d)
                for i, d in enumerate(self.drones)
                if i != drone_id
            ]

            nearest_distance = min(
                math.hypot(
                    hold["east"] - p[0],
                    hold["north"] - p[1],
                )
                for p in other_positions
            )

            hold_time = now - hold["started"]

            if (
                hold_time >= MIN_HOLD_TIME
                and nearest_distance > RELEASE_DISTANCE
            ):

                self.get_logger().info(
                    f"{held['name']}: conflict cleared, resuming route."
                )

                del self.holds[drone_id]

        # Detect new conflicts.

        for i, j, tca, distance in self.predict_conflicts():

            # Hold the higher-numbered drone.

            hold_id = max(i, j)

            if hold_id in self.holds:
                continue

            position = self.current_enu(self.drones[hold_id])

            self.holds[hold_id] = {
                "east": position[0],
                "north": position[1],
                "started": now,
            }

            self.get_logger().warning(
                f"CPA CONFLICT: UAV {i + 1} / UAV {j + 1} | "
                f"CPA={distance:.2f} m | "
                f"TCA={tca:.2f} s | "
                f"HOLD UAV {hold_id + 1}"
            )

    # --------------------------------------------------------
    # ROUTE MANAGEMENT
    # --------------------------------------------------------

    def get_mission_target(self, drone_id):

        route = self.drones[drone_id]["route"]
        index = self.mission_index[drone_id]

        if index >= len(route):
            return None

        east, north = route[index]

        return east, north, self.target_altitude

    def update_mission_progress(self):

        for i, d in enumerate(self.drones):

            if i in self.holds:
                continue

            target = self.get_mission_target(i)

            if target is None:
                continue

            east, north = self.current_enu(d)

            distance = math.hypot(
                target[0] - east,
                target[1] - north,
            )

            altitude_error = abs(
                d["global"].alt - self.target_altitude
            )

            if (
                distance < WAYPOINT_TOLERANCE
                and altitude_error < 0.8
            ):

                self.mission_index[i] += 1

                self.get_logger().info(
                    f"{d['name']} reached waypoint "
                    f"{self.mission_index[i]}."
                )

    def mission_finished(self):

        return all(
            self.mission_index[i] >= len(self.drones[i]["route"])
            for i in range(3)
        )

    # --------------------------------------------------------
    # APPLY TARGETS
    # --------------------------------------------------------

    def send_flight_targets(self):

        self.update_holds()

        for i, d in enumerate(self.drones):

            if d["status"].nav_state == 18:
                continue

            if i in self.holds:

                target = self.holds[i]

                east = target["east"]
                north = target["north"]
                altitude = self.target_altitude

            elif self.phase == "TAKEOFF":

                east, north, altitude = self.takeoff_targets[i]

            else:

                target = self.get_mission_target(i)

                if target is None:
                    east, north = self.current_enu(d)
                    altitude = self.target_altitude

                else:
                    east, north, altitude = target

            ned = self.enu_to_ned(
                d,
                east,
                north,
                altitude,
            )

            self.publish_setpoint(
                d,
                ned[0],
                ned[1],
                ned[2],
            )

    # --------------------------------------------------------
    # TAKEOFF COMPLETION
    # --------------------------------------------------------

    def takeoff_finished(self):

        for d in self.drones:

            altitude = d["global"].alt

            if altitude < self.target_altitude - 0.7:
                return False

        return True

    # --------------------------------------------------------
    # LANDING
    # --------------------------------------------------------

    def request_landing(self):

        for d in self.drones:

            if d["status"].nav_state == 18:
                continue

            self.send_command(d, 21)

    def all_landed_and_disarmed(self):

        return all(
            d["land"].landed
            and d["status"].arming_state == 1
            for d in self.drones
        )

    # --------------------------------------------------------
    # MAIN CONTROL LOOP
    # --------------------------------------------------------

    def control_loop(self):

        now = time.monotonic()

        if self.phase == "WAITING_FOR_DATA":

            if not self.telemetry_ready():
                return

            self.anchor_lat = self.drones[0]["global"].lat
            self.anchor_lon = self.drones[0]["global"].lon

            average_altitude = sum(
                d["global"].alt for d in self.drones
            ) / 3.0

            self.target_altitude = (
                average_altitude + TAKEOFF_HEIGHT
            )

            self.takeoff_targets = []

            for d in self.drones:

                east, north = self.current_enu(d)

                self.takeoff_targets.append(
                    (east, north, self.target_altitude)
                )

            self.phase = "PREFLIGHT"
            self.phase_started = now

            self.get_logger().info(
                "GPS telemetry received from all three drones."
            )

            self.get_logger().info(
                f"Common target altitude: "
                f"{self.target_altitude:.2f} m AMSL"
            )

        if self.phase == "PREFLIGHT":

            if not self.preflight_ready():

                if now - self.phase_started > 60.0:

                    self.get_logger().error(
                        "Preflight checks did not pass. "
                        "No drone will be armed."
                    )

                    self.timer.cancel()

                return

            self.get_logger().info(
                "Preflight checks passed for all three drones."
            )

            self.phase = "PRESTREAM"
            self.phase_started = now

        if self.phase == "PRESTREAM":

            for d in self.drones:

                local = d["local"]

                self.publish_setpoint(
                    d,
                    local.x,
                    local.y,
                    local.z,
                )

            if now - self.phase_started >= 2.0:

                self.phase = "OFFBOARD"
                self.last_command_time = 0.0

                self.get_logger().info(
                    "Offboard setpoint warm-up complete."
                )

        if self.phase == "OFFBOARD":

            # Keep publishing setpoints to ALL drones.
            # PX4 requires a continuous stream in Offboard mode.
            for d in self.drones:

                local = d["local"]

                self.publish_setpoint(
                    d,
                    local.x,
                    local.y,
                    local.z,
                )

            if now - self.last_command_time >= 2.0:

                for d in self.drones:

                    if d["status"].nav_state != 14:

                        self.send_command(
                            d,
                            176,
                            1.0,
                            6.0,
                        )

                self.last_command_time = now

            if self.all_offboard():

                self.phase = "ARMING"
                self.last_command_time = 0.0

                self.get_logger().info(
                    "All three drones confirmed in OFFBOARD."
                )

        if self.phase == "ARMING":

            for d in self.drones:

                if d["status"].nav_state != 14:
                    self.get_logger().error(
                        f"{d['name']} left OFFBOARD. "
                        "Arming sequence stopped."
                    )
                    return

                # Maintain the Offboard setpoint stream while arming.
                local = d["local"]

                self.publish_setpoint(
                    d,
                    local.x,
                    local.y,
                    local.z,
                )

            if now - self.last_command_time >= 2.0:

                for d in self.drones:

                    if d["status"].arming_state != 2:

                        self.send_command(
                            d,
                            400,
                            1.0,
                        )

                self.last_command_time = now

            if self.all_armed():

                self.phase = "TAKEOFF"

                self.get_logger().info(
                    "All three drones armed. "
                    "Beginning autonomous takeoff."
                )

        if self.phase == "TAKEOFF":

            if not self.all_armed() or not self.all_offboard():
                self.get_logger().error(
                    "Unexpected vehicle state during takeoff. "
                    "Holding current setpoints."
                )
                return

            self.send_flight_targets()

            if self.takeoff_finished():

                self.phase = "MISSION"

                self.get_logger().info(
                    "All drones reached the common altitude."
                )

                self.get_logger().info(
                    "Starting three intersecting delivery routes."
                )

        elif self.phase == "MISSION":

            if not self.all_armed() or not self.all_offboard():
                self.get_logger().error(
                    "Unexpected vehicle state during mission. "
                    "Check PX4/QGroundControl."
                )
                return

            self.update_mission_progress()

            self.send_flight_targets()

            if self.mission_finished():

                self.phase = "LANDING"
                self.last_command_time = 0.0

                self.get_logger().info(
                    "All three delivery destinations reached."
                )

                self.get_logger().info(
                    "Requesting autonomous landing."
                )

        elif self.phase == "LANDING":

            for d in self.drones:

                if d["status"].nav_state == 18:
                    continue

                if d["status"].nav_state == 14:

                    local = d["local"]

                    self.publish_setpoint(
                        d,
                        local.x,
                        local.y,
                        local.z,
                    )

            if now - self.last_command_time >= 3.0:

                self.request_landing()
                self.last_command_time = now

            for d in self.drones:

                if (
                    d["status"].nav_state == 18
                    and d["land"].landed
                    and d["status"].arming_state == 1
                ):
                    self.get_logger().info(
                        f"{d['name']}: landing confirmed and disarmed."
                    )

            if self.all_landed_and_disarmed():

                self.phase = "COMPLETE"

                self.get_logger().info(
                    "======================================"
                )
                self.get_logger().info(
                    " SKY MIND MISSION COMPLETED"
                )
                self.get_logger().info(
                    " All three drones landed and disarmed."
                )
                self.get_logger().info(
                    "======================================"
                )

                self.timer.cancel()

        if now - self.last_report_time >= 5.0:

            self.last_report_time = now

            self.get_logger().info(
                f"Mission phase: {self.phase}"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    print("")
    print("======================================")
    print("       SKY MIND - THREE DRONES")
    print("======================================")
    print("This controller can arm and fly all three SITL drones.")
    print("Ensure Gazebo and QGroundControl are running.")
    print("")

    confirmation = input(
        "Type START to authorize the simulation: "
    )

    if confirmation.strip() != "START":
        print("Start cancelled. No drone commands sent.")
        return

    rclpy.init()

    node = SkyMindController()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        print("\nController interrupted.")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
PY
