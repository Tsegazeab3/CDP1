import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from px4_msgs.msg import VehicleLocalPosition
import math


class DualDroneMonitor(Node):

    def __init__(self):
        super().__init__('dual_drone_monitor')

        self.drone1 = None
        self.drone2 = None

        self.sub1 = self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position_v1',
            self.drone1_callback,
            qos_profile_sensor_data
        )

        self.sub2 = self.create_subscription(
            VehicleLocalPosition,
            '/uav_1/fmu/out/vehicle_local_position_v1',
            self.drone2_callback,
            qos_profile_sensor_data
        )

        self.timer = self.create_timer(1.0, self.display_data)

    def drone1_callback(self, msg):
        self.drone1 = (msg.x, msg.y, msg.z)

    def drone2_callback(self, msg):
        self.drone2 = (msg.x, msg.y, msg.z)

    def display_data(self):

        if self.drone1 is None or self.drone2 is None:
            self.get_logger().info('Waiting for both drones...')
            return

        x1, y1, z1 = self.drone1
        x2, y2, z2 = self.drone2

        distance = math.sqrt(
            (x2 - x1) ** 2 +
            (y2 - y1) ** 2 +
            (z2 - z1) ** 2
        )

        print('\n========== SKYMIND MONITOR ==========')
        print(f'Drone 1 position: ({x1:.3f}, {y1:.3f}, {z1:.3f})')
        print(f'Drone 2 position: ({x2:.3f}, {y2:.3f}, {z2:.3f})')
        print(f'Distance between drones: {distance:.3f} metres')
        print('=====================================')


def main(args=None):

    rclpy.init(args=args)
    node = DualDroneMonitor()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
