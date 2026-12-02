# Launch: Gazebo + ros_gz bridge + coverage node (+ status window when not headless).
#   ros2 launch coverage_control coverage.launch.py
#   ros2 launch coverage_control coverage.launch.py headless:=true duration:=240
# headless:=true  -> Gazebo server only (no GUI, no status window, no in-scene markers)
# duration:=<s>   -> stop and save coverage_gazebo.npz automatically after <s> seconds of sim time
import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction, DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

N = 8


def setup(context):
    headless = LaunchConfiguration('headless').perform(context).lower() in ('1', 'true', 'yes')
    duration = float(LaunchConfiguration('duration').perform(context))
    world = os.path.join(get_package_share_directory('coverage_control'), 'worlds', 'arena.sdf')

    bridge_args = []
    if not headless:
        bridge_args += ['/marker@visualization_msgs/msg/Marker]gz.msgs.Marker']
    for j in range(2):
        bridge_args += [f'/model/plume{j}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
                        f'/model/plume{j}/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry']
    for i in range(N):
        bridge_args += [f'/model/r{i}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
                        f'/model/r{i}/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry']

    gz = ['gz', 'sim', '-r', '-s', world] if headless else ['gz', 'sim', '-r', world]
    acts = [ExecuteProcess(cmd=gz, output='screen'),
            Node(package='ros_gz_bridge', executable='parameter_bridge',
                 arguments=bridge_args, output='screen')]
    if not headless:
        acts.append(TimerAction(period=6.0, actions=[ExecuteProcess(cmd=[   # oblique camera
            'gz', 'service', '-s', '/gui/move_to/pose', '--reqtype', 'gz.msgs.GUICamera',
            '--reptype', 'gz.msgs.Boolean', '--timeout', '3000', '--req',
            'pose: {position: {x: 0.0, y: -2.6, z: 2.4} orientation: {x: 0, y: 0.342, z: 0, w: 0.940}}'])]))
        acts.append(Node(package='coverage_control', executable='dashboard', output='screen'))
    acts.append(Node(package='coverage_control', executable='coverage_node', output='screen',
                     parameters=[{'n_robots': N, 'duration': duration, 'markers': not headless}]))
    return acts


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('duration', default_value='0.0'),
        OpaqueFunction(function=setup),
    ])
