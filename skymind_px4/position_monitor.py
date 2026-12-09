import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from px4_msgs.msg import VehicleLocalPosition


class PositionMonitor(Node):

    def __init__(self):
        super().__init__('skymind_position_monitor')

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=10
        )

        self.positions = {
            'UAV 1': None,
            'UAV 2': None
        }

        self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position_v1',
            lambda msg: self.update('UAV 1', msg),
            qos
        )

        self.create_subscription(
            VehicleLocalPosition,
            '/uav_1/fmu/out/vehicle_local_position_v1',
            lambda msg: self.update('UAV 2', msg),
            qos
        )

        self.create_timer(1.0, self.display)

    def update(self, name, msg):
        self.positions[name] = msg

    def display(self):
        print('\033[2J\033[H', end='')
        print('========== SKY MIND POSITION MONITOR ==========')

        for name, msg in self.positions.items():
            print(f'\n{name}')

            if msg is None:
                print('Waiting for telemetry...')
                continue

            print(f'X: {msg.x:.2f} m')
            print(f'Y: {msg.y:.2f} m')
            print(f'Z: {msg.z:.2f} m')
            print(f'Reference altitude: {msg.ref_alt:.3f} m')
            print(f'Global altitude valid: {msg.z_global}')
            print(f'Altitude valid: {msg.z_valid}')
            print(f'VX: {msg.vx:.2f} m/s')
            print(f'VY: {msg.vy:.2f} m/s')
            print(f'VZ: {msg.vz:.2f} m/s')
            print(f'Valid: {msg.xy_valid and msg.z_valid}')

        print('\n===============================================')


def main():
    rclpy.init()
    node = PositionMonitor()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
