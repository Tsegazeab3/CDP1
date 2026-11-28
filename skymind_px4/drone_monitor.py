import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from px4_msgs.msg import VehicleLocalPosition


class DroneMonitor(Node):
    def __init__(self):
        super().__init__('skymind_drone_monitor')

        self.drones = {
            'Drone 1': None,
            'Drone 2': None
        }

        qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT
        )

        self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position_v1',
            lambda msg: self.update('Drone 1', msg),
            qos
        )

        self.create_subscription(
            VehicleLocalPosition,
            '/uav_1/fmu/out/vehicle_local_position_v1',
            lambda msg: self.update('Drone 2', msg),
            qos
        )

        self.create_timer(1.0, self.display)

    def update(self, name, msg):
        self.drones[name] = msg

    def display(self):
        print('\n' + '=' * 45)
        print('       SKYMIND LIVE DRONE MONITOR')
        print('=' * 45)

        for name, msg in self.drones.items():
            print(f'\n{name}:')

            if msg is None:
                print('  Waiting for telemetry...')
                continue

            print(f'  Position (m): x={msg.x:.2f}, y={msg.y:.2f}, z={msg.z:.2f}')
            print(f'  Velocity (m/s): vx={msg.vx:.2f}, vy={msg.vy:.2f}, vz={msg.vz:.2f}')
            print(f'  Position valid: XY={msg.xy_valid}, Z={msg.z_valid}')
            print(f'  Heading ready: {msg.heading_good_for_control}')


def main():
    rclpy.init()
    node = DroneMonitor()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
