"""ROS 2 node: same core.py algorithm as the Python/Robotarium versions (UNTESTED).
Per tick: odometry -> sample virtual plume -> RFF update -> Voronoi centroids -> coverage control
-> CBF filter -> Twist. Also drives the visible plume models and draws a logger in the Gazebo
scene using /marker (HUD text, per-robot status labels, centroid spheres and robot-to-centroid lines)."""
import json, colorsys
import numpy as np, rclpy
from std_msgs.msg import String
from rclpy.node import Node
from geometry_msgs.msg import Twist, Point
from nav_msgs.msg import Odometry
from visualization_msgs.msg import Marker
from .core import (Domain, RFFEstimator, ExploreMap, voronoi_centroids, sensing_footprint,
                   coverage_control, pairwise_cbf, min_separation)
from .field import PlumeField

TEXT, SPHERE, LINES = Marker.TEXT_VIEW_FACING, Marker.SPHERE, Marker.LINE_LIST


def colour(m, r, g, b, a=1.0):
    m.color.r, m.color.g, m.color.b, m.color.a = float(r), float(g), float(b), float(a)


class CoverageNode(Node):
    def __init__(self):
        super().__init__('coverage_node')
        self.n = self.declare_parameter('n_robots', 8).value
        self.duration = float(self.declare_parameter('duration', 0.0).value)
        self.markers = bool(self.declare_parameter('markers', True).value)
        self.dt = 0.05
        self.P = np.full((self.n, 2), np.nan)
        self.PL = np.full((2, 2), np.nan)                     # visible plume model positions
        self.dom = Domain(-1.6, 1.6, -1.0, 1.0, res=0.04)
        self.est = RFFEstimator(tau=1.5, prior=10.0, noise=0.05, lengthscale=0.30, seed=0)
        self.est.cache_grid(self.dom.Q)
        self.xmap = ExploreMap(self.dom.Q)
        self.plume = PlumeField(drift=True, seed=7)
        self.rng = np.random.default_rng(11)
        self.t, self.k, self.hist, self.rmse = 0.0, 0, [], float('nan')
        self.pos = []
        self.pubs = [self.create_publisher(Twist, f'/model/r{i}/cmd_vel', 10) for i in range(self.n)]
        self.ppubs = [self.create_publisher(Twist, f'/model/plume{j}/cmd_vel', 10) for j in range(2)]
        self.mpub = self.create_publisher(Marker, '/marker', 50)
        self.spub = self.create_publisher(String, '/coverage/status', 10)
        for i in range(self.n):
            self.create_subscription(Odometry, f'/model/r{i}/odometry', lambda m, i=i: self._odom(i, m), 10)
        for j in range(2):
            self.create_subscription(Odometry, f'/model/plume{j}/odometry', lambda m, j=j: self._podom(j, m), 10)
        self.create_timer(self.dt, self.tick)

    def _odom(self, i, m):
        self.P[i] = (m.pose.pose.position.x, m.pose.pose.position.y)

    def _podom(self, j, m):
        self.PL[j] = (m.pose.pose.position.x, m.pose.pose.position.y)

    # ------------------------------------------------------------- markers
    def _marker(self, ns, mid, typ, x=0.0, y=0.0, z=0.0, scale=0.05, rgba=(1, 1, 1, 1), text=''):
        m = Marker()
        m.header.frame_id = 'world'
        m.ns, m.id, m.type, m.action = ns, mid, typ, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), float(z)
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = float(scale)
        colour(m, *rgba)
        m.text = text
        return m

    def draw(self, P, C, state, H, sep, peak, active):
        pub = self.mpub.publish
        hud = (f'COVERAGE OF A DRIFTING PLUME   t = {self.t:5.1f} s\n'
               f'cost H = {H:.4f}   min separation = {sep:.2f} m   map error (RMSE) = {self.rmse:.3f}\n'
               f'learned peak = ({peak[0]:+.2f}, {peak[1]:+.2f})   robots avoiding neighbours: {active}/{self.n}')
        pub(self._marker('hud', 0, TEXT, 0.0, 1.55, 0.55, 0.11, (1, 1, 0.6, 1), hud))
        for i in range(self.n):
            pub(self._marker('status', i, TEXT, P[i, 0], P[i, 1], 0.30, 0.07, (1, 1, 1, 1), f'r{i}: {state[i]}'))
            pub(self._marker('centroid', i, SPHERE, C[i, 0], C[i, 1], 0.02, 0.05, (0.2, 1.0, 0.3, 0.9)))
            ln = self._marker('link', i, LINES, scale=0.008, rgba=(0.2, 1.0, 0.3, 0.9))
            ln.points = [Point(x=float(P[i, 0]), y=float(P[i, 1]), z=0.01),
                         Point(x=float(C[i, 0]), y=float(C[i, 1]), z=0.01)]
            pub(ln)
        legend = ('LEGEND\nred/orange clouds = pollutant plume (true)\nblue dot = where robots think the peak is\n'
                  'green dot + line = robot target (Voronoi centroid)\nblue disc = sensing range (0.2 m)')
        pub(self._marker('legend', 0, TEXT, -1.0, -1.45, 0.35, 0.07, (0.8, 1, 0.8, 1), legend))
        pub(self._marker('peak', 0, SPHERE, peak[0], peak[1], 0.02, 0.07, (0.2, 0.4, 1.0, 0.9)))

    # ---------------------------------------------------------------- tick
    def tick(self):
        # keep the visible plume following the analytic centres (feed-forward + correction)
        c_now = np.array(self.plume.centers(self.t))
        c_nxt = np.array(self.plume.centers(self.t + self.dt))
        for j in range(2):
            v = (c_nxt[j] - c_now[j]) / self.dt
            if not np.isnan(self.PL[j]).any():
                v = v + 3.0 * (c_now[j] - self.PL[j])
            msg = Twist(); msg.linear.x, msg.linear.y = float(v[0]), float(v[1]); self.ppubs[j].publish(msg)
        if np.isnan(self.P).any():
            return
        P = self.P.copy()
        X = sensing_footprint(P, self.rng, 6, 0.2)
        self.est.update(X, self.plume.measure(X, self.t), self.dt)
        self.xmap.update(P, self.dt)
        w = self.xmap.density(self.est.predict_cached(), self.dt)
        C, _, _, _ = voronoi_centroids(P, self.dom.Q, w, self.dom.dA)
        Unom = coverage_control(P, C, gain=1.0, vmax=0.15)
        U = pairwise_cbf(P, Unom, d_safe=0.15, gamma=5.0, vmax=0.2)
        for i, pub in enumerate(self.pubs):
            msg = Twist(); msg.linear.x, msg.linear.y = float(U[i, 0]), float(U[i, 1]); pub.publish(msg)

        wt = self.plume.value(self.dom.Q, self.t)
        H = voronoi_centroids(P, self.dom.Q, wt, self.dom.dA)[3]
        sep = min_separation(P)
        if self.k % 10 == 0:
            self.rmse = float(np.sqrt(np.mean((self.est.predict_cached() - wt) ** 2)))
        self.hist.append((self.t, H, sep, self.rmse))
        self.pos.append(P.copy())

        if self.markers and self.k % 10 == 0:                  # logger at 2 Hz
            grid = self.est.predict_cached()
            peak = self.dom.Q[np.argmax(grid)]
            dens = self.est.predict(P)
            d = np.linalg.norm(P - C, axis=1)
            avoid = np.linalg.norm(U - Unom, axis=1) > 0.01
            state = []
            for i in range(self.n):
                if self.t < 2.0:
                    state.append('LEARNING: first samples')
                elif avoid[i]:
                    state.append('AVOIDING a neighbour (safety filter)')
                elif d[i] < 0.03:
                    state.append('HOLDING at centroid, sampling plume' if dens[i] > 0.5 * grid.max()
                                 else 'HOLDING at centroid, clean zone')
                elif dens[i] > 0.5 * grid.max():
                    state.append(f'IN PLUME, moving to centroid ({d[i]:.2f} m)')
                else:
                    state.append(f'SEARCHING, moving to centroid ({d[i]:.2f} m)')
            self.draw(P, C, state, H, sep, peak, int(avoid.sum()))
            rows = []
            for i in range(self.n):
                rr, gg, bb = colorsys.hsv_to_rgb(i / self.n, 0.75, 0.95)
                rows.append(dict(id=i, x=float(P[i, 0]), y=float(P[i, 1]), state=state[i],
                                 d=float(d[i]), dens=float(dens[i]), avoid=bool(avoid[i]),
                                 rgb='#%02x%02x%02x' % (int(rr * 255), int(gg * 255), int(bb * 255))))
            self.spub.publish(String(data=json.dumps(dict(
                t=self.t, H=H, sep=sep, rmse=self.rmse, peak=[float(peak[0]), float(peak[1])],
                centers=[[float(a), float(b)] for a, b in self.plume.centers(self.t)], robots=rows))))
            self.get_logger().info(f't={self.t:5.1f} H={H:.4f} sep={sep:.2f} rmse={self.rmse:.3f} '
                                   f'avoiding={int(avoid.sum())}')
        if (not self.markers) and self.k % 40 == 0:            # headless: terminal log at 0.5 Hz
            self.get_logger().info(f't={self.t:6.1f} H={H:.4f} sep={sep:.2f} rmse={self.rmse:.3f}')
        self.t += self.dt
        self.k += 1
        if self.duration > 0 and self.t >= self.duration:
            self.get_logger().info(f'reached duration {self.duration:.0f}s, saving and shutting down')
            rclpy.shutdown()


def main():
    rclpy.init(); node = CoverageNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    h = np.array(node.hist)
    if len(h):
        np.savez('coverage_gazebo.npz', t=h[:, 0], H=h[:, 1], sep=h[:, 2], rmse=h[:, 3], P=np.array(node.pos))
        print('saved coverage_gazebo.npz in', __import__('os').getcwd())
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
