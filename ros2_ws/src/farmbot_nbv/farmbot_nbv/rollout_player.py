"""
ROS 2 node: replays an RL next-best-view episode on the FarmBot model.

  /joint_states  (sensor_msgs/JointState)        5 joints, smoothly interpolated, 30 Hz
                 -> robot_state_publisher turns them into TF, RViz draws the robot
  /nbv/markers   (visualization_msgs/MarkerArray) in base_link:
                 faint plants = ground truth (what exists), bright = what the camera has discovered,
                 the camera path, the camera's field of view, and a text line with the coverage

This mirrors the paper's ROS pipeline (policy action -> camera pose -> robot joints), with the FarmBot's
closed-form inverse kinematics in place of MoveIt. The episode itself was computed by the RL simulator
(nbv_rl/tools/export_rollout.py), so this node needs only numpy, not PyTorch.

Parameters: rollout (path to .npz; default = the demo shipped with the package), rate (RL steps per
second, default 3), loop (bool), hold (seconds to pause at the end before looping), show_truth (bool).
"""
import os

import numpy as np
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from farmbot_nbv.rollout import JOINT_NAMES, Rollout, frustum_lines

LEAF, STEM = (0.15, 0.80, 0.25), (0.55, 0.35, 0.15)


def _points(xyz):
    return [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in xyz]


class RolloutPlayer(Node):
    def __init__(self):
        super().__init__("nbv_rollout_player")
        default = os.path.join(get_package_share_directory("farmbot_nbv"), "rollouts", "demo.npz")
        self.declare_parameter("rollout", default)
        flexible = ParameterDescriptor(dynamic_typing=True)          # accept rate:=5 as well as 5.0
        self.declare_parameter("rate", 3.0, flexible)
        self.declare_parameter("loop", True)
        self.declare_parameter("hold", 4.0, flexible)
        self.declare_parameter("show_truth", True)
        path = self.get_parameter("rollout").value or default
        self.ro = Rollout(path)
        self.rate = float(self.get_parameter("rate").value)
        self.loop = bool(self.get_parameter("loop").value)
        self.hold = float(self.get_parameter("hold").value)
        self.show_truth = bool(self.get_parameter("show_truth").value)
        self.get_logger().info(f"replaying {path}: policy '{self.ro.policy}', {self.ro.n_steps} steps "
                               f"at {self.rate} steps/s, final leaf coverage {self.ro.roi_cov[-1]:.2f}")

        self.js_pub = self.create_publisher(JointState, "joint_states", 10)
        self.mk_pub = self.create_publisher(MarkerArray, "nbv/markers", 10)
        self.t0 = self.get_clock().now()
        self.last_step = -1
        self.last_truth = None
        self.create_timer(1.0 / 30.0, self.tick)

    # ------------------------------------------------------------------ timer
    def tick(self):
        now = self.get_clock().now()
        elapsed = (now - self.t0).nanoseconds * 1e-9
        t = elapsed * self.rate
        if t > self.ro.n_steps + self.hold * self.rate:
            if self.loop:                                        # restart the episode
                self.t0, t, self.last_step = now, 0.0, -1
                self.publish_markers(0, clear=True)
            else:
                t = self.ro.n_steps

        js = JointState()
        js.header.stamp = now.to_msg()
        js.name = JOINT_NAMES
        js.position = [float(v) for v in self.ro.joints_at(t)]
        self.js_pub.publish(js)

        step = int(min(t, self.ro.n_steps))
        if step != self.last_step:
            self.last_step = step
            self.publish_markers(step)

    # ------------------------------------------------------------------ markers
    def _marker(self, mid, ns, mtype, frame="base_link"):
        m = Marker()
        m.header.frame_id = frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.pose.orientation.w = 1.0
        m.lifetime = Duration(sec=0)
        return m

    def _cubes(self, mid, ns, xyz, rgb, alpha, size):
        if len(xyz) == 0:                                        # RViz rejects an empty cube list:
            m = self._marker(mid, ns, Marker.CUBE_LIST)          # remove the marker instead
            m.action = Marker.DELETE
            return m
        m = self._marker(mid, ns, Marker.CUBE_LIST)
        m.scale.x = m.scale.y = m.scale.z = size
        m.color = ColorRGBA(r=rgb[0], g=rgb[1], b=rgb[2], a=alpha)
        m.points = _points(xyz)
        return m

    def publish_markers(self, step, clear=False):
        ro, arr = self.ro, MarkerArray()
        if clear:
            d = Marker(); d.action = Marker.DELETEALL
            arr.markers.append(d)
        size = max(ro.voxel * 2.0, 0.01)                         # 1 cm cubes: visible from afar

        now = self.get_clock().now().nanoseconds * 1e-9          # ground truth: re-send every 2 s only
        if self.show_truth and (self.last_truth is None or now - self.last_truth > 2.0 or clear):
            self.last_truth = now
            arr.markers.append(self._cubes(0, "truth_leaf", ro.gt_roi, LEAF, 0.25, size))
            arr.markers.append(self._cubes(1, "truth_stem", ro.gt_occ, STEM, 0.25, size))

        leaf, stem = ro.discovered(step)
        arr.markers.append(self._cubes(2, "seen_leaf", leaf, LEAF, 1.0, size))
        arr.markers.append(self._cubes(3, "seen_stem", stem, STEM, 1.0, size))

        path = self._marker(4, "camera_path", Marker.LINE_STRIP)
        path.scale.x = 0.006
        path.color = ColorRGBA(r=0.2, g=0.6, b=1.0, a=0.9)
        path.points = _points(ro.pos[:step + 1]) if step > 0 else _points(ro.pos[:1]) * 2
        arr.markers.append(path)

        fr = self._marker(5, "field_of_view", Marker.LINE_LIST, frame="camera_link")
        fr.scale.x = 0.004
        fr.color = ColorRGBA(r=1.0, g=0.85, b=0.1, a=0.9)
        fr.points = _points(frustum_lines(ro.hfov, ro.vfov, 0.35))
        arr.markers.append(fr)

        txt = self._marker(6, "status", Marker.TEXT_VIEW_FACING)
        txt.pose.position = Point(x=1.0, y=1.4, z=1.5)
        txt.scale.z = 0.07
        txt.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        txt.text = (f"{ro.policy.upper()} policy\nstep {step}/{ro.n_steps}\n"
                    f"leaf {100 * ro.roi_cov[step]:.0f}%\nstem {100 * ro.occ_cov[step]:.0f}%")
        arr.markers.append(txt)
        self.mk_pub.publish(arr)


def main():
    rclpy.init()
    node = RolloutPlayer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
