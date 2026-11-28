import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from px4_msgs.msg import VehicleLocalPosition

class PositionMonitor(Node):
    def __init__(self):
        super().__init__('altitude_reference_monitor')

        self.drones = {
            'UAV 1': '/fmu/out/vehicle_local_position_v1',
            'UAV 2': '/uav_1/fmu/out/vehicle_local_position_v1',
            'UAV 3': '/uav_2/fmu/out/vehicle_local_position_v1'
        }

        self.positions = {name: None for name in self.drones}

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=10
        )

        for name, topic in self.drones.items():
            self.create_subscription(
                VehicleLocalPosition,
                topic,
                lambda msg, drone=name: self.update_position(drone, msg),
                qos
            )

        self.create_timer(0.5, self.display_positions)

    def update_position(self, drone, msg):
        self.positions[drone] = msg

    def display_positions(self):
        print("\033[2J\033[H", end='')
        print("========== SKY MIND POSITION MONITOR ==========")

        for drone, msg in self.positions.items():
            print(f"\n{drone}")

            if msg is None:
                print("Waiting for telemetry...")
                continue

            print(f"X: {msg.x:.2f} m")
            print(f"Y: {msg.y:.2f} m")
            print(f"Z: {msg.z:.2f} m")
            print(f"Reference altitude: {msg.ref_alt:.3f} m")
            print(f"Global altitude reference valid: {msg.z_global}")
            print(f"VX: {msg.vx:.2f} m/s")
            print(f"VY: {msg.vy:.2f} m/s")
            print(f"VZ: {msg.vz:.2f} m/s")
            print(f"Valid: {msg.xy_valid and msg.z_valid}")

        print("\n===============================================")

def main():
    rclpy.init()
    node = PositionMonitor()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
