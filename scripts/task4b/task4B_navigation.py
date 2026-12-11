#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 3B of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          5062
# Author List:		Anudeep, karthik, Kalesha Shaik, Naveen Pagidela
# Filename:		    task4B_navigation.py
# Functions:
#			        path_callback, odom_callback, scan_callback, ultrasonic_callback,
#                   control_loop, track_path, choose_heading, corridor_hits, gap_towards,
#                   final_control, back_off, request_replan, start_recovery, check_stuck
# Nodes:		    ebot_navigation_node
#			        Publishing Topics  - [ /cmd_vel, /task3b/replan_request ]
#                   Subscribing Topics - [ /ebot_path, /odom, /scan, /ultrasonic_rl,
#                                          /ultrasonic_rr ]


################### IMPORT MODULES #######################

import math
import signal
import sys
from collections import deque

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
    qos_profile_sensor_data,
)

from geometry_msgs.msg import PointStamped, Twist
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan


##################### TASK CONSTANTS #######################

path_topic = '/ebot_path'
odom_topic = '/odom'
cmd_vel_topic = '/cmd_vel'
scan_topic = '/scan'
rear_topics = ('/ultrasonic_rl', '/ultrasonic_rr')
replan_topic = '/task3b/replan_request'
map_frame = 'map'

# eBot body (collision box 0.62 x 0.49 m) and the LiDAR mount (rplidar_joint).
HALF_LENGTH_M = 0.31
HALF_WIDTH_M = 0.245
LIDAR_X_M = 0.2555
LIDAR_YAW = 0.0068

# Guard. In a Task 3B practice run the eBot tracked its path to 1.6 cm and still drove into
# a rock that stood ~10-15 cm from where /map drew it, then pushed against it for ~110 s.
# Every scan is now checked against the space the body is about to sweep.
GUARD_RANGE_M = 3.0              # returns farther than this are ignored by the guard
GUARD_MARGIN_M = 0.06            # extra width each side of the body
GUARD_MIN_POINTS = 2             # returns in a corridor needed to call it blocked (noise ~40 mm)
LOOK_AHEAD_M = 0.9               # free distance ahead of the bumper wanted at full speed
STOP_GAP_M = 0.12                # obstacle this close ahead of the bumper: blocked
SLOW_GAIN = 0.5                  # speed limit = SLOW_GAIN * (gap - STOP_GAP_M)
SLOW_MIN_MPS = 0.06
NUDGE_OFFSETS_M = (0.0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.35, -0.35)  # inside the 0.5 m corridor
NUDGE_MAX_SPEED_MPS = 0.25
NUDGE_HYSTERESIS_M = 0.08        # keep the current sidestep unless another is this much clearer
SCAN_MAX_AGE_S = 0.5
# While turning in place on uneven ground the LiDAR clips the eBot's own front wheels: returns
# at 0.22-0.29 m, +-68-81 deg, base frame (0.29-0.36, +-0.22-0.28). Returns that far to the
# side and that close to the corners are the eBot itself.
SELF_MIN_ANGLE_RAD = math.radians(55.0)
SELF_BOX_X_M = 0.40
SELF_BOX_Y_M = 0.30

# Recovery: blocked or stuck -> wait -> back off -> ask the planner for a new path.
# Turning in place drifts: in a practice run a 2.5 rad turn at home moved the eBot 13 cm
# (skid-steer wheels on uneven ground). After the final turn, drive back if it drifted.
FINAL_REACQUIRE_M = 0.25        # drive back (more turning, more drift) only beyond this
FINAL_MAX_REACQUIRES = 1         # a second drive-back re-drifted just as far (0.21 -> 0.20 m)
# The 90 deg turn at home drifted 0.13-0.21 m at up to 0.9 rad/s; skid-steer slip grows with
# wheel speed, so the final in-place turn is slower.
FINAL_TURN_MAX_RPS = 0.4
# Evaluation run 2: the turn drifted the eBot out of the 0.30 m final zone, path tracking
# turned it back (fast), the final turn resumed, and it wandered for 88 s into an unmapped
# obstacle south of home - no bonus. Once inside the final zone it now stays in the final
# approach (unless pushed this far away) and never waits silently.
FINAL_UNLATCH_M = 0.60
FINAL_BLOCK_WAIT_S = 3.0         # something at the bumper this long: do the final turn here
# Most of that drift lies along the heading (practice run: 0.25 m along, 0.05 m across), so
# after the final turn a straight creep forward/back fixes it without turning again.
FINAL_ALIGN_DONE_M = 0.03        # along-heading error that is good enough
FINAL_ALIGN_LATERAL_M = 0.30     # creep out the along-heading part of any drift: no turning
FINAL_ALIGN_SPEED_MPS = 0.10
FINAL_ALIGN_TIMEOUT_S = 6.0
REAR_CREEP_CLEAR_M = 0.10        # home has a wall ~0.15 m behind the rear sensors

BLOCKED_WAIT_S = 1.5
BACKOFF_DISTANCE_M = 0.25
BACKOFF_SPEED_MPS = 0.10
BACKOFF_TIMEOUT_S = 4.0
REAR_CLEAR_M = 0.30
REPLAN_TIMEOUT_S = 6.0
STUCK_WINDOW_S = 2.5             # commanded forward this long ...
STUCK_MIN_MOVE_M = 0.05          # ... yet moved less than this: stuck on something unseen
STUCK_MIN_CMD_MPS = 0.05

# Odometry jitters by up to ~65 mm while the eBot stands still: smooth it for control.
ODOM_ALPHA = 0.3
# In a practice run every topic stalled for 2.4 s (wall clock) and the eBot drove 0.64 m
# blind on its last command; the frozen pose then looked like "stuck". With odometry older
# than this the eBot stops and no stuck verdict is made.
ODOM_MAX_AGE_S = 0.3


##################### CLASS DEFINITION #######################

class ebot_navigation(Node):
    '''
    ___CLASS___

    Description:    Follows the latched path on /ebot_path with pure pursuit, guarded by the
                    LiDAR: slows down for obstacles, sidesteps them inside the 0.5 m path
                    corridor, and when blocked or stuck backs off and asks the planner for a
                    new path instead of pushing against a rock.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ebot_navigation
        '''

        super().__init__(
            'ebot_navigation_node',
            parameter_overrides=[
                rclpy.parameter.Parameter(
                    'use_sim_time', rclpy.Parameter.Type.BOOL, True)
            ],
        )

        latched = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )

        ############ Topic SUBSCRIPTIONS ############

        self.path_sub = self.create_subscription(
            Path, path_topic, self.path_callback, latched)
        self.odom_sub = self.create_subscription(
            Odometry, odom_topic, self.odom_callback, 10)
        self.scan_sub = self.create_subscription(
            LaserScan, scan_topic, self.scan_callback, qos_profile_sensor_data)
        self.rear_subs = [
            self.create_subscription(
                LaserScan, topic, lambda msg, i=i: self.ultrasonic_callback(i, msg),
                qos_profile_sensor_data)
            for i, topic in enumerate(rear_topics)]

        ############ Topic PUBLISHERS ############

        self.cmd_pub = self.create_publisher(Twist, cmd_vel_topic, 10)
        self.replan_pub = self.create_publisher(PointStamped, replan_topic, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        self.timer = self.create_timer(0.05, self.control_loop)

        self.path = None
        self.odom = None                    # smoothed pose {'x', 'y', 'yaw'}
        self.odom_stamp = None              # stamp (sim time) of the latest odometry
        self.path_received = False
        self.navigation_complete = False
        self.closest_segment = 0
        self.final_state = 'DRIVE'
        self.final_reacquires = 0
        self.final_align_t0 = None
        self.final_latched = False
        self.final_block_t0 = None
        self.last_path_warning = None

        # Tracking (unchanged from Task 3A, which tracked within 0.10-0.21 m)
        self.max_linear_velocity = 0.38
        self.max_angular_velocity = 0.90
        self.min_linear_velocity = 0.06
        self.lookahead_min = 0.28
        self.lookahead_max = 0.48
        self.waypoint_tolerance = 0.08
        self.final_position_tolerance = 0.30
        self.final_turn_radius = 0.12
        self.final_yaw_tolerance = 0.05
        self.min_turn_velocity = 0.15
        self.max_allowed_cross_track = 0.45
        self.pure_pursuit_gain = 1.8
        self.heading_gain = 1.5

        # Guard and recovery state
        self.scan_points = None             # latest LiDAR returns in the base frame (N x 2)
        self.scan_t = None
        self.rear_range = [float('inf'), float('inf')]
        self.mode = 'TRACK'                 # TRACK / BACKOFF / WAIT_REPLAN
        self.blocked_since = None           # when every heading first came up blocked
        self.mode_t0 = 0.0
        self.block_point = None             # map-frame point that blocked the eBot
        self.backoff_start = None
        self.nudge = 0.0
        self.motion_hist = deque()          # (t, x, y, commanded forward speed)

        self.get_logger().info(
            'Task 3B follower started: pure pursuit + LiDAR guard, sidestep and recovery.')

    # ==========================================================
    # Helpers
    # ==========================================================

    @staticmethod
    def wrap_angle(angle):
        '''Wraps an angle to [-pi, pi].'''
        return math.atan2(math.sin(angle), math.cos(angle))

    @staticmethod
    def quaternion_to_yaw(q):
        '''Yaw (rad) of a quaternion.'''
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def now_s(self):
        '''Current (simulation) time in seconds.'''
        return self.get_clock().now().nanoseconds * 1e-9

    def set_mode(self, mode):
        '''Switches the guard/recovery mode and logs it.'''
        if mode != self.mode:
            self.get_logger().info(f'Follower mode: {self.mode} -> {mode}')
        self.mode = mode
        self.mode_t0 = self.now_s()

    def to_map(self, bx, by):
        '''A base-frame point to the map frame, with the current pose.'''
        c, s = math.cos(self.odom['yaw']), math.sin(self.odom['yaw'])
        return self.odom['x'] + c * bx - s * by, self.odom['y'] + s * bx + c * by

    def to_base(self, mx, my):
        '''A map-frame point to the base frame, with the current pose.'''
        dx, dy = mx - self.odom['x'], my - self.odom['y']
        c, s = math.cos(self.odom['yaw']), math.sin(self.odom['yaw'])
        return c * dx + s * dy, -s * dx + c * dy

    # ==========================================================
    # Callbacks
    # ==========================================================

    def path_callback(self, msg):
        '''
        Description:    Accepts a map-frame path (a new one replaces the old one).

        Args:
            msg (Path):    The path to follow
        '''

        if msg.header.frame_id != map_frame:
            self.get_logger().error(
                f'Rejected /ebot_path with frame {msg.header.frame_id!r}; '
                f'expected {map_frame!r}.')
            return

        if len(msg.poses) < 2:
            self.get_logger().error('Rejected /ebot_path: at least two poses are required.')
            return

        if any(p.header.frame_id not in ('', map_frame) for p in msg.poses):
            self.get_logger().error('Rejected /ebot_path: a pose has the wrong frame.')
            return

        self.path = msg
        self.path_received = True
        self.navigation_complete = False
        self.closest_segment = 0
        self.final_state = 'DRIVE'
        self.final_reacquires = 0
        self.final_align_t0 = None
        self.final_latched = False
        self.final_block_t0 = None
        self.nudge = 0.0
        self.blocked_since = None
        self.motion_hist.clear()
        self.set_mode('TRACK')
        self.get_logger().info(
            f'Accepted {len(msg.poses)}-pose path: '
            f'({msg.poses[0].pose.position.x:.2f},'
            f'{msg.poses[0].pose.position.y:.2f}) -> '
            f'({msg.poses[-1].pose.position.x:.2f},'
            f'{msg.poses[-1].pose.position.y:.2f})')

    def odom_callback(self, msg):
        '''
        Description:    Low-pass filters the odometry pose (it jitters by centimetres).

        Args:
            msg (Odometry):    Pose of the base
        '''

        p = msg.pose.pose.position
        yaw = self.quaternion_to_yaw(msg.pose.pose.orientation)
        self.odom_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.odom is None:
            self.odom = {'x': p.x, 'y': p.y, 'yaw': yaw}
            return
        a = ODOM_ALPHA
        self.odom['x'] += a * (p.x - self.odom['x'])
        self.odom['y'] += a * (p.y - self.odom['y'])
        self.odom['yaw'] = self.wrap_angle(
            self.odom['yaw'] + a * self.wrap_angle(yaw - self.odom['yaw']))

    def scan_callback(self, msg):
        '''
        Description:    Keeps the latest LiDAR returns, in the base frame.

        Args:
            msg (LaserScan):    One sweep of the front LiDAR
        '''

        ranges = np.asarray(msg.ranges, dtype=float)
        angles = msg.angle_min + np.arange(ranges.size) * msg.angle_increment + LIDAR_YAW
        ok = (np.isfinite(ranges) & (ranges > msg.range_min + 0.02)
              & (ranges < min(GUARD_RANGE_M, msg.range_max - 0.1)))
        px = LIDAR_X_M + ranges[ok] * np.cos(angles[ok])
        py = ranges[ok] * np.sin(angles[ok])
        own_wheels = ((np.abs(angles[ok]) > SELF_MIN_ANGLE_RAD)
                      & (np.abs(px) <= SELF_BOX_X_M) & (np.abs(py) <= SELF_BOX_Y_M))
        self.scan_points = np.stack([px[~own_wheels], py[~own_wheels]], axis=1)
        self.scan_t = self.now_s()

    def ultrasonic_callback(self, index, msg):
        '''
        Description:    Nearest return of a rear ultrasonic sensor (used before reversing).

        Args:
            index (int):          0 = rear left, 1 = rear right
            msg (LaserScan):      The sensor's few beams
        '''

        ranges = [r for r in msg.ranges if math.isfinite(r) and r > msg.range_min]
        self.rear_range[index] = min(ranges) if ranges else float('inf')

    # ==========================================================
    # Guard
    # ==========================================================

    def corridor_hits(self, tx, ty, length):
        '''
        Distances (along the heading) of the LiDAR returns inside the strip the body sweeps
        when driving from here towards base-frame point (tx, ty), out to 'length' past the
        bumper. Returns an empty array when nothing is there.
        '''

        if self.scan_points is None or self.scan_points.size == 0:
            return np.zeros(0)
        norm = math.hypot(tx, ty)
        if norm < 1e-6:
            return np.zeros(0)
        ux, uy = tx / norm, ty / norm
        px, py = self.scan_points[:, 0], self.scan_points[:, 1]
        along = px * ux + py * uy
        across = np.abs(px * uy - py * ux)
        inside = ((along > 0.15) & (along < HALF_LENGTH_M + length)
                  & (across < HALF_WIDTH_M + GUARD_MARGIN_M))
        return along[inside]

    def gap_towards(self, tx, ty, look=LOOK_AHEAD_M):
        '''Free distance ahead of the bumper towards (tx, ty); inf when the corridor is clear.'''

        hits = self.corridor_hits(tx, ty, look)
        if hits.size < GUARD_MIN_POINTS:
            return float('inf')
        return float(np.sort(hits)[GUARD_MIN_POINTS - 1]) - HALF_LENGTH_M

    def choose_heading(self, base_target, normal, look):
        '''
        Description:    Picks the steering target: the path's own pure-pursuit point if the
                        body can pass, else the smallest sideways shift of it (inside the
                        0.5 m corridor) that is clear. Prefers the previous shift, so the
                        choice does not flicker between scans.

        Args:
            base_target (tuple):  pure-pursuit point on the path, base frame
            normal (tuple):       unit vector to the left of the path, base frame
            look (float):         how far past the bumper to check (the path still ahead)

        Returns:
            tuple:                (target_x, target_y, gap_m, offset_m)
        '''

        options = []
        for offset in NUDGE_OFFSETS_M:
            tx = base_target[0] + offset * normal[0]
            ty = base_target[1] + offset * normal[1]
            options.append((tx, ty, self.gap_towards(tx, ty, look), offset))
        clear = [o for o in options if o[2] == float('inf')]
        if clear:
            for option in clear:                      # keep the current sidestep while it is clear
                if option[3] == self.nudge:
                    return option
            return min(clear, key=lambda o: abs(o[3]))
        best = max(options, key=lambda o: o[2])
        for option in options:                        # no flip-flopping between near-equal gaps
            if option[3] == self.nudge and option[2] >= best[2] - NUDGE_HYSTERESIS_M:
                return option
        return best

    def obstacle_point_ahead(self):
        '''Map-frame point of the nearest return straight ahead (where the eBot is blocked).'''

        hits = self.corridor_hits(1.0, 0.0, LOOK_AHEAD_M)
        if hits.size == 0:
            return self.to_map(HALF_LENGTH_M + 0.10, 0.0)
        return self.to_map(float(np.min(hits)), 0.0)

    # ==========================================================
    # Recovery
    # ==========================================================

    def check_stuck(self, commanded):
        '''
        True when the eBot has been told to drive forward for STUCK_WINDOW_S but has not
        moved: something the LiDAR cannot see (too low) is holding it.
        '''

        now = self.now_s()
        self.motion_hist.append((now, self.odom['x'], self.odom['y'], commanded))
        while self.motion_hist and now - self.motion_hist[0][0] > STUCK_WINDOW_S:
            self.motion_hist.popleft()
        if len(self.motion_hist) < 10 or now - self.motion_hist[0][0] < 0.9 * STUCK_WINDOW_S:
            return False
        if min(h[3] for h in self.motion_hist) < STUCK_MIN_CMD_MPS:
            return False
        first, last = self.motion_hist[0], self.motion_hist[-1]
        return math.hypot(last[1] - first[1], last[2] - first[2]) < STUCK_MIN_MOVE_M

    def back_off(self):
        '''Reverses slowly (rear sensors permitting), then asks for a new path.'''

        moved = math.hypot(self.odom['x'] - self.backoff_start[0],
                           self.odom['y'] - self.backoff_start[1])
        rear_clear = min(self.rear_range) > REAR_CLEAR_M
        timed_out = self.now_s() - self.mode_t0 > BACKOFF_TIMEOUT_S
        if moved < BACKOFF_DISTANCE_M and rear_clear and not timed_out:
            command = Twist()
            command.linear.x = -BACKOFF_SPEED_MPS
            self.cmd_pub.publish(command)
            return
        self.stop_robot()
        self.get_logger().warn(
            f'Backed off {moved:.2f} m (rear {min(self.rear_range):.2f} m); asking for a new path.')
        self.request_replan()

    def request_replan(self):
        '''Sends the blocking point to the planner, which plans from here around it.'''

        msg = PointStamped()
        msg.header.frame_id = map_frame
        msg.header.stamp = self.get_clock().now().to_msg()
        bx, by = self.block_point if self.block_point else (float('nan'), float('nan'))
        msg.point.x, msg.point.y = float(bx), float(by)
        self.replan_pub.publish(msg)
        self.set_mode('WAIT_REPLAN')

    def start_recovery(self, reason, point):
        '''Stops, remembers where it got blocked, and starts backing off.'''

        self.stop_robot()
        self.block_point = point
        self.backoff_start = (self.odom['x'], self.odom['y'])
        self.motion_hist.clear()
        self.get_logger().warn(
            f'{reason} at ({self.odom["x"]:.2f},{self.odom["y"]:.2f}); '
            f'obstacle near ({point[0]:.2f},{point[1]:.2f}). Backing off.')
        self.set_mode('BACKOFF')

    # ==========================================================
    # Path geometry (unchanged from Task 3A)
    # ==========================================================

    def stop_robot(self):
        '''Publishes a zero velocity.'''
        self.cmd_pub.publish(Twist())

    def pose_xy(self, index):
        '''(x, y) of path pose 'index'.'''
        p = self.path.poses[index].pose.position
        return p.x, p.y

    def segment_projection(self, x, y, index):
        '''Projection of (x, y) on path segment 'index': (px, py, ratio, signed cross-track).'''
        x1, y1 = self.pose_xy(index)
        x2, y2 = self.pose_xy(index + 1)
        dx = x2 - x1
        dy = y2 - y1
        length_sq = dx * dx + dy * dy
        if length_sq <= 1e-12:
            return x1, y1, 0.0, 0.0
        ratio = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / length_sq))
        px = x1 + ratio * dx
        py = y1 + ratio * dy
        # Positive error is to the left of the direction of travel.
        cross_track = ((x - px) * dy - (y - py) * dx) / math.sqrt(length_sq)
        return px, py, ratio, cross_track

    def closest_on_path(self):
        '''Closest point on the path, searching forward from the current segment.'''
        best = None
        start = max(0, min(self.closest_segment, len(self.path.poses) - 2))
        end = len(self.path.poses) - 2
        for index in range(start, end + 1):
            projection = self.segment_projection(self.odom['x'], self.odom['y'], index)
            distance = math.hypot(self.odom['x'] - projection[0], self.odom['y'] - projection[1])
            if best is None or distance < best[0]:
                best = (distance, index, projection)
        self.closest_segment = best[1]
        return best

    def point_at_distance(self, segment_index, ratio, distance):
        '''The point 'distance' further along the path from (segment_index, ratio).'''
        index = segment_index
        remaining = distance
        x, y = self.pose_xy(index)
        x2, y2 = self.pose_xy(index + 1)
        segment_remaining = math.hypot(x2 - x, y2 - y) * (1.0 - ratio)
        while remaining > segment_remaining and index < len(self.path.poses) - 2:
            remaining -= segment_remaining
            index += 1
            x, y = self.pose_xy(index)
            x2, y2 = self.pose_xy(index + 1)
            segment_remaining = math.hypot(x2 - x, y2 - y)
        length = math.hypot(x2 - x, y2 - y)
        if length <= 1e-12:
            return x, y
        start_ratio = ratio if index == segment_index else 0.0
        ratio = min(1.0, start_ratio + remaining / length)
        return x + ratio * (x2 - x), y + ratio * (y2 - y)

    def remaining_length(self, segment_index, ratio):
        '''Path length from (segment_index, ratio) to the final pose.'''
        x1, y1 = self.pose_xy(segment_index)
        x2, y2 = self.pose_xy(segment_index + 1)
        total = math.hypot(x2 - x1, y2 - y1) * (1.0 - ratio)
        for index in range(segment_index + 1, len(self.path.poses) - 1):
            xa, ya = self.pose_xy(index)
            xb, yb = self.pose_xy(index + 1)
            total += math.hypot(xb - xa, yb - ya)
        return total

    def publish_drive_command(self, linear_x, angular_z):
        '''Publishes a forward-only drive command within the speed limits.'''
        command = Twist()
        command.linear.x = max(0.0, min(self.max_linear_velocity, linear_x))
        command.angular.z = max(-self.max_angular_velocity,
                                min(self.max_angular_velocity, angular_z))
        self.cmd_pub.publish(command)
        return command.linear.x

    # ==========================================================
    # Control
    # ==========================================================

    def final_control(self):
        '''
        Description:    The last part of a leg, latched once inside the final zone: drive
                        onto the goal (turning slowly), turn in place to the goal yaw, creep
                        straight to correct drift along the heading, at most one drive-back
                        for drift across it, then stop. Every step is logged.
        '''

        final_pose = self.path.poses[-1].pose
        goal_x = final_pose.position.x
        goal_y = final_pose.position.y
        distance = math.hypot(goal_x - self.odom['x'], goal_y - self.odom['y'])
        goal_yaw = self.quaternion_to_yaw(final_pose.orientation)
        yaw_error = self.wrap_angle(goal_yaw - self.odom['yaw'])

        if self.final_state == 'DRIVE' and distance <= self.final_turn_radius:
            self.final_state = 'TURN'
            self.final_block_t0 = None
            self.get_logger().info(
                f'Final approach: {distance:.2f} m from the goal; turning to its yaw '
                f'({yaw_error:+.2f} rad).')

        if self.final_state == 'DRIVE':
            target_yaw = math.atan2(goal_y - self.odom['y'], goal_x - self.odom['x'])
            heading_error = self.wrap_angle(target_yaw - self.odom['yaw'])
            angular = max(-FINAL_TURN_MAX_RPS, min(FINAL_TURN_MAX_RPS, self.heading_gain * heading_error))
            speed = min(0.18, max(self.min_linear_velocity, distance * 0.9))
            if abs(heading_error) > 0.70:
                speed = 0.0
            tx, ty = self.to_base(goal_x, goal_y)
            if speed > 0.0 and self.corridor_hits(tx, ty, 0.05).size >= GUARD_MIN_POINTS:
                speed = 0.0                           # something right at the bumper
                now = self.now_s()
                if self.final_block_t0 is None:
                    self.final_block_t0 = now
                    self.get_logger().warn(
                        f'Final approach: obstacle at the bumper, {distance:.2f} m from the goal.')
                elif now - self.final_block_t0 > FINAL_BLOCK_WAIT_S:
                    self.final_state = 'TURN'
                    self.get_logger().warn(
                        f'Final approach: still blocked; turning to the goal yaw here, '
                        f'{distance:.2f} m from the goal.')
            else:
                self.final_block_t0 = None
            sent = self.publish_drive_command(speed, angular)
            if self.check_stuck(sent):
                self.start_recovery('Stuck near the goal', self.obstacle_point_ahead())
            return

        if abs(yaw_error) <= self.final_yaw_tolerance and self.final_align(goal_x, goal_y, yaw_error):
            return

        if (abs(yaw_error) <= self.final_yaw_tolerance and distance > FINAL_REACQUIRE_M
                and self.final_reacquires < FINAL_MAX_REACQUIRES):
            self.final_reacquires += 1
            self.final_state = 'DRIVE'
            self.get_logger().warn(
                f'Turning drifted the eBot {distance:.2f} m off the goal; driving back '
                f'({self.final_reacquires}/{FINAL_MAX_REACQUIRES}).')
            return

        if abs(yaw_error) > self.final_yaw_tolerance:
            turn = self.heading_gain * yaw_error
            if abs(turn) < self.min_turn_velocity:
                turn = math.copysign(self.min_turn_velocity, yaw_error)
            turn = max(-FINAL_TURN_MAX_RPS, min(FINAL_TURN_MAX_RPS, turn))
            self.publish_drive_command(0.0, turn)
            return

        self.stop_robot()
        self.navigation_complete = True
        self.get_logger().info(
            f'Final pose reached and robot stopped: {distance:.2f} m from the goal, '
            f'yaw error {yaw_error:+.3f} rad.')

    def final_align(self, goal_x, goal_y, yaw_error):
        '''
        Facing the goal yaw: creep straight forward/back onto the goal while the error lies
        along the heading. Returns True while it is still creeping.
        '''

        along, across = self.to_base(goal_x, goal_y)
        if abs(along) <= FINAL_ALIGN_DONE_M or abs(across) > FINAL_ALIGN_LATERAL_M:
            return False
        if self.final_align_t0 is None:
            self.final_align_t0 = self.now_s()
            self.get_logger().info(
                f'Final creep: {along:+.2f} m along the heading ({across:+.2f} m across).')
        if self.now_s() - self.final_align_t0 > FINAL_ALIGN_TIMEOUT_S:
            return False
        speed = max(-FINAL_ALIGN_SPEED_MPS, min(FINAL_ALIGN_SPEED_MPS, 1.2 * along))
        if speed < 0.0 and min(self.rear_range) < REAR_CREEP_CLEAR_M:
            return False
        if speed > 0.0 and self.corridor_hits(1.0, 0.0, 0.05).size >= GUARD_MIN_POINTS:
            return False
        command = Twist()
        command.linear.x = speed
        command.angular.z = self.heading_gain * yaw_error
        self.cmd_pub.publish(command)
        return True

    def track_path(self):
        '''Pure pursuit along the path, with the guard choosing a clear heading and speed.'''

        closest_distance, segment_index, projection = self.closest_on_path()
        if closest_distance > self.max_allowed_cross_track and self.last_path_warning != segment_index:
            # Never stand still here (that would end the run): steer back onto the path.
            self.get_logger().warn(
                f'Cross-track error {closest_distance:.3f} m; steering back onto the path.')
            self.last_path_warning = segment_index

        lookahead = max(self.lookahead_min,
                        min(self.lookahead_max, 0.20 + 0.75 * closest_distance))
        target_x, target_y = self.point_at_distance(segment_index, projection[2], lookahead)
        ahead_x, ahead_y = self.point_at_distance(segment_index, projection[2], lookahead + 0.10)

        # Base-frame pure-pursuit point and the path's left normal there.
        base_tx, base_ty = self.to_base(target_x, target_y)
        tangent_x, tangent_y = ahead_x - target_x, ahead_y - target_y
        norm = math.hypot(tangent_x, tangent_y)
        if norm < 1e-6:
            tangent_x, tangent_y, norm = target_x - self.odom['x'], target_y - self.odom['y'], 1.0
            norm = max(math.hypot(tangent_x, tangent_y), 1e-6)
        c, s = math.cos(self.odom['yaw']), math.sin(self.odom['yaw'])
        tbx = (c * tangent_x + s * tangent_y) / norm
        tby = (-s * tangent_x + c * tangent_y) / norm
        normal = (-tby, tbx)

        stale = self.scan_t is None or self.now_s() - self.scan_t > SCAN_MAX_AGE_S
        # Obstacles beyond the goal (the wall past the ore drop, the arm station, the wall
        # below home) are not in the way: only check as far as the path still goes.
        look = min(LOOK_AHEAD_M, self.remaining_length(segment_index, projection[2]) + 0.05)
        if abs(math.atan2(base_ty, base_tx)) > 1.0:
            # Turning in place towards the path (no forward motion): no sidestep needed.
            target_forward, target_left, gap, offset = base_tx, base_ty, float('inf'), 0.0
        else:
            target_forward, target_left, gap, offset = self.choose_heading(
                (base_tx, base_ty), normal, look)
        if offset != self.nudge:
            self.get_logger().info(
                f'Guard: sidestep {offset:+.2f} m (clear ahead: '
                f'{"yes" if gap == float("inf") else f"{gap:.2f} m"})')
            self.nudge = offset

        heading_error = math.atan2(target_left, target_forward)
        if gap <= STOP_GAP_M:
            # Every heading inside the corridor is blocked: no forward motion, but keep
            # turning towards the most open heading. Only while already facing it does the
            # wait count; then back off and ask for a new path.
            self.publish_drive_command(0.0, self.heading_gain * heading_error)
            self.check_stuck(0.0)                     # not driving forward: no stuck verdict
            now = self.now_s()
            if abs(heading_error) > 0.5:
                self.blocked_since = None
            elif self.blocked_since is None:
                self.blocked_since = now
                self.get_logger().warn(f'Guard: blocked, obstacle {max(gap, 0.0):.2f} m ahead.')
            elif now - self.blocked_since > BLOCKED_WAIT_S:
                self.blocked_since = None
                self.start_recovery('Blocked', self.obstacle_point_ahead())
            return
        self.blocked_since = None

        target_distance = math.hypot(target_forward, target_left)
        if target_distance <= self.waypoint_tolerance:
            self.closest_segment = min(segment_index + 1, len(self.path.poses) - 2)
            self.stop_robot()
            self.check_stuck(0.0)
            return

        curvature = 2.0 * target_left / max(target_distance * target_distance, 1e-6)
        angular = self.pure_pursuit_gain * curvature + self.heading_gain * heading_error

        speed = self.max_linear_velocity
        speed *= max(0.20, math.cos(heading_error))
        speed *= max(0.35, 1.0 - closest_distance / self.max_allowed_cross_track)
        speed = min(speed, max(self.min_linear_velocity, 0.55 / (1.0 + abs(curvature))))
        if gap != float('inf'):
            speed = min(speed, max(SLOW_MIN_MPS, SLOW_GAIN * (gap - STOP_GAP_M)))
        if offset != 0.0:
            speed = min(speed, NUDGE_MAX_SPEED_MPS)
        if stale:
            speed = min(speed, SLOW_MIN_MPS)          # no fresh scan: creep
        if abs(heading_error) > 1.0:
            speed = 0.0

        sent = self.publish_drive_command(speed, angular)
        if self.check_stuck(sent):
            self.start_recovery('Stuck: commanded forward but not moving', self.obstacle_point_ahead())

    def control_loop(self):
        '''Timer: track the path, or run the blocked / back-off / replan recovery.'''

        if not self.path_received or self.odom is None or self.navigation_complete:
            self.stop_robot()
            return

        if len(self.path.poses) < 2:
            self.stop_robot()
            return

        if self.odom_stamp is None or self.now_s() - self.odom_stamp > ODOM_MAX_AGE_S:
            self.stop_robot()                         # no fresh pose: do not drive blind
            self.motion_hist.clear()                  # and do not mistake it for "stuck"
            self.get_logger().warn('Odometry is stale; holding still until it resumes.',
                                   throttle_duration_sec=2.0)
            return

        elapsed = self.now_s() - self.mode_t0
        if self.mode == 'BACKOFF':
            self.back_off()
            return
        if self.mode == 'WAIT_REPLAN':
            self.stop_robot()
            if elapsed > REPLAN_TIMEOUT_S:
                self.get_logger().warn('No new path arrived; resuming the current one.')
                self.set_mode('TRACK')
            return

        final_x, final_y = self.pose_xy(len(self.path.poses) - 1)
        distance = math.hypot(final_x - self.odom['x'], final_y - self.odom['y'])
        if self.final_latched and distance > FINAL_UNLATCH_M:
            self.final_latched = False                # pushed well away: track the path again
            self.final_state = 'DRIVE'
            self.get_logger().warn(f'Left the final zone ({distance:.2f} m); following the path again.')
        if self.final_latched or distance <= self.final_position_tolerance:
            if not self.final_latched:
                self.final_latched = True
                self.get_logger().info(f'Final approach started {distance:.2f} m from the goal.')
            self.final_control()
            return

        self.track_path()


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ebot_navigation class to perform its task
    '''

    rclpy.init(args=sys.argv)
    node = None
    try:
        node = ebot_navigation()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass                                    # Ctrl+C: exit cleanly (the evaluator waits for it)
    finally:
        # ros2 launch forwards a second SIGINT; ignore it so cleanup finishes.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if node is not None:
            try:
                node.stop_robot()
            except Exception:                   # the context may already be shut down
                pass
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
