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
# Filename:		    task4B_planning.py
# Functions:
#			        mapcb, odomcb, scancb, replancb, map_to_grid, grid_to_map,
#                   inflate_obstacles, build_clearance, seen_obstacles, plan_robust,
#                   astar_clearance, smooth_path, path_is_valid, heuristic, plan_path,
#                   publish_path, request_ore_package, is_still, check_arrival,
#                   process_planning
# Nodes:		    ebot_planner_node
#			        Publishing Topics  - [ /ebot_path ]
#                   Subscribing Topics - [ /map, /odom, /scan, /task3b/package_removed,
#                                          /task3b/replan_request ]
#                   Service Clients    - [ /spawn_ore_package ]


################### IMPORT MODULES #######################

import rclpy
import signal
import sys
import math
import heapq
import numpy as np

from collections import deque

from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from scipy import ndimage

from rclpy.qos import (
    QoSProfile,
    QoSHistoryPolicy,
    QoSReliabilityPolicy,
    QoSDurabilityPolicy
)

from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from std_srvs.srv import Trigger


##################### TASK CONSTANTS #######################

# The map is published ONCE, as the world loads, and held for late subscribers.
map_topic = '/map'

# Your follower reads the path from here, with the same held-message QoS.
path_topic = '/ebot_path'

odom_topic = '/odom'
scan_topic = '/scan'
spawn_service = '/spawn_ore_package'
package_removed_topic = '/task3b/package_removed'
replan_topic = '/task3b/replan_request'      # sent by the follower when it is blocked

# Every pose in the path, and the path itself, is in this frame.
map_frame = 'map'

# The three points of the lap: (x, y) in metres and yaw in radians, in the map frame.
# At the ore drop pose and the arm pose either yaw, 0.0 or 3.14, is valid.
home_pose = (0.0, 0.0, 0.0)
ore_drop_pose = (6.0, 1.9, 0.0)
handover_pose = (0.0, 1.9, math.pi)

# The lap, as (start, end) of each step, in the order they are driven.
# At the ore drop pose and the arm pose, either yaw 0.0 or ±3.14 is valid.
# Choose yaws that match the natural travel direction so the eBot does not
# need a large in-place rotation at each destination.
#   Step 1: robot travels right (+x), arrives facing 0.0 — natural.
#   Step 2: robot travels left  (-x), arrives facing π   — natural.
#   Steps 3 and 4 repeat steps 1 and 2 from the arm: there and back for package two.
#   Step 5: robot travels down  (-y), starts facing π, must finish at yaw 0.0.
steps = [
    (home_pose, ore_drop_pose),                         # step 1: yaw 0 → 0
    (ore_drop_pose, handover_pose),                     # step 2: first package to the arm
    (handover_pose, ore_drop_pose),                     # step 3: back for the second package
    (ore_drop_pose, handover_pose),                     # step 4: second package to the arm
    (handover_pose, home_pose),                         # step 5: return after handover
]


##################### TASK 3B PLANNING CONSTANTS #######################

# Measured in a Task 3B practice bag: rocks stand up to ~10-14 cm (p99 ~20 cm) away from
# where /map draws them, and the old shortest path passed every rock at exactly its 0.30 m
# inflation - one displaced rock stopped the eBot on leg 2. The eBot's body is 0.62 x 0.49 m
# (half-width 0.245 m, corner radius 0.395 m). Paths therefore keep the largest clearance
# the map allows (up to MAX_CLEARANCE_M), and the LiDAR adds the rocks as they really are.
HARD_CLEARANCE_M = 0.30          # never closer than this to a mapped or seen obstacle
MAX_CLEARANCE_M = 0.60           # bottleneck clearance searched up to this
PREFERRED_CLEARANCE_M = 0.80     # below this, cells cost more (keeps paths mid-gap)
CLEARANCE_COST_GAIN = 4.0
ENDPOINT_RELAX_M = 0.45          # the fixed task poses only need HARD_CLEARANCE_M
PLAN_CELL_FACTOR = 5             # planning grid = 5 map cells (2.5 cm)
PATH_MIN_MAP_CLEARANCE_M = 0.29  # every published point/segment, checked on the full map
REPLAN_START_MIN_M = 0.25        # a mid-leg replan may start this close (body half-width)
# Turning in place drifts the eBot (13 cm for a 2.5 rad turn at home in a practice run), so
# every path ends with a straight run-in along the goal's yaw: the eBot arrives already
# facing the right way. Inside ENDPOINT_RELAX_M, so the run-in start is held to the same
# clearance as the goal itself.
RUN_IN_M = 0.40

# LiDAR obstacle memory (the scanner sits 0.2555 m ahead of the base, rplidar_joint).
LIDAR_X_M = 0.2555
LIDAR_YAW = 0.0068
SEEN_MAX_RANGE_M = 4.0           # range noise is ~40 mm; farther returns smear more
SEEN_MIN_HITS = 6                # returns needed around a cell (3x3) to mark it
SEEN_IGNORE_RADIUS_M = 0.40      # returns this close to the base are not obstacles
SEEN_MAX_TURN_RATE = 0.4         # skip scans taken while turning fast (pose lag)
VIRTUAL_OBSTACLE_RADIUS_M = 0.20 # marked where the follower got blocked
REPLAN_MIN_INTERVAL_S = 3.0
MAX_REPLANS_PER_STEP = 6

# Odometry jitters by up to ~65 mm and reports phantom speeds of up to 0.08 m/s while the
# eBot stands still, so "still" is judged from the averaged position over a window.
STILL_WINDOW_S = 0.6
STILL_MAX_MOVE_M = 0.015
STILL_MAX_TURN_RAD = 0.02


##################### CLASS DEFINITION #######################

class ebot_planner(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to read the map, plan a path for each
                    step of the lap, publish it on /ebot_path, and request the ore package
                    at the end of step 1.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ebot_planner
        '''

        # use_sim_time is set here, not on the command line, so this node runs on the
        # simulation clock however it is started.
        super().__init__(
            'ebot_planner_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        # A held message: kept by the publisher and handed to anyone who subscribes later.
        latched = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

        ############ Topic SUBSCRIPTIONS ############

        self.map_sub = self.create_subscription(OccupancyGrid, map_topic, self.mapcb, latched)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)
        self.package_removed_sub = self.create_subscription(
            Bool, package_removed_topic, self.package_removed_cb, 10)
        self.scan_sub = self.create_subscription(
            LaserScan, scan_topic, self.scancb, qos_profile_sensor_data)
        self.replan_sub = self.create_subscription(
            PointStamped, replan_topic, self.replancb, 10)

        ############ Topic PUBLISHERS ############

        self.path_pub = self.create_publisher(Path, path_topic, latched)

        ############ Service CLIENTS ############

        self.spawn_client = self.create_client(Trigger, spawn_service)

        ############ Constructor VARIABLES/OBJECTS ############

        plan_rate = 0.1
        self.timer = self.create_timer(plan_rate, self.process_planning)

        self.grid = None                    # the map (from mapcb())
        self.odom = None                    # where the base is (from odomcb())
        self.step = 0                       # which step of the lap is next (index into 'steps')

        # Map metadata
        self.map_width = None
        self.map_height = None
        self.map_resolution = None
        self.map_origin_x = None
        self.map_origin_y = None
        self.occupancy_array = None

        # Inflated costmap
        self.inflated_grid = None
        self.inflation_radius_m = 0.30
        self.inflation_done = False

        # Path planning
        self.resample_spacing_m = 0.15      # spacing between resampled waypoints

        # Clearance fields (built once from /map) and the LiDAR obstacle memory
        self.map_clearance = None           # metres to the nearest mapped obstacle, per map cell
        self.plan_clearance = None          # the same on the coarse planning grid (block minimum)
        self.plan_res = None
        self.seen_hits = None               # LiDAR returns per planning cell
        self.odom_hist = deque()            # (t, x, y, yaw) for the stillness check

        # Replanning on the follower's request
        self.replan_point = None
        self.replan_pending = False
        self.last_replan_t = -1e9
        self.replans_this_step = 0

        # Mission state machine
        #   PLAN        – plan and publish the path for self.step
        #   FOLLOW      – wait for the follower to finish this step
        #   SETTLE      – wait 1.5 seconds for robot to come to an absolute stop
        #   ORE_WAIT    – standing at ore drop, ready to call the service
        #   ORE_PENDING – service called, waiting for the future to complete
        #   DONE        – all five steps complete
        self.state = 'PLAN'

        self.settle_start_time = None
        self.step_path_published = False

        # Ore package service tracking
        self.ore_requested = False
        self.ore_future = None
        self.package_removed = False

        # Arrival tolerances (match the task spec exactly)
        # The evaluator's limits are 0.30 m and 0.15 rad; the follower finishes within
        # 0.05 rad, so a pose at the yaw limit is one taken mid-correction.
        self.position_tolerance = 0.30
        self.yaw_tolerance = 0.10

        self.get_logger().info('Planner node started.')

    def package_removed_cb(self, message):
        if message.data:
            self.package_removed = True
            self.get_logger().info(
                'Arm reported package removed; eBot may return home.')


    def mapcb(self, data):
        '''
        Description:    Callback function for the map topic.
                        Use this function to receive the occupancy grid of the arena.

        Args:
            data (OccupancyGrid):    The arena, one value per cell
        '''

        self.map_width = data.info.width
        self.map_height = data.info.height
        self.map_resolution = data.info.resolution
        self.map_origin_x = data.info.origin.position.x
        self.map_origin_y = data.info.origin.position.y

        self.occupancy_array = np.array(
            data.data, dtype=np.int8
        ).reshape((self.map_height, self.map_width))

        self.grid = [
            list(data.data[row * self.map_width:(row + 1) * self.map_width])
            for row in range(self.map_height)
        ]

        self.get_logger().info(
            f"Map received: {self.map_width}x{self.map_height}, "
            f"resolution={self.map_resolution:.3f} m/cell, "
            f"origin=({self.map_origin_x:.3f}, {self.map_origin_y:.3f})"
        )
        self.build_clearance()


    def odomcb(self, data):
        '''
        Description:    Callback function for the odometry topic.
                        Use this function to receive where the base currently is.

        Args:
            data (Odometry):    Pose and velocity of the base
        '''

        position = data.pose.pose.position
        orientation = data.pose.pose.orientation

        siny_cosp = 2.0 * (orientation.w * orientation.z + orientation.x * orientation.y)
        cosy_cosp = 1.0 - 2.0 * (orientation.y * orientation.y + orientation.z * orientation.z)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        self.odom = {
            'x': position.x,
            'y': position.y,
            'yaw': yaw,
            'linear_x': data.twist.twist.linear.x,
            'linear_y': data.twist.twist.linear.y,
            'angular_z': data.twist.twist.angular.z,
        }

        now = self.get_clock().now().nanoseconds * 1e-9
        self.odom_hist.append((now, position.x, position.y, yaw))
        while self.odom_hist and now - self.odom_hist[0][0] > STILL_WINDOW_S:
            self.odom_hist.popleft()


    def scancb(self, data):
        '''
        Description:    Callback function for the LiDAR. Adds every return to the obstacle
                        memory, so plans avoid the rocks where they really are.

        Args:
            data (LaserScan):    One sweep of the front LiDAR
        '''

        if self.seen_hits is None or self.odom is None:
            return
        if abs(self.odom['angular_z']) > SEEN_MAX_TURN_RATE:
            return

        ranges = np.asarray(data.ranges, dtype=float)
        angles = data.angle_min + np.arange(ranges.size) * data.angle_increment
        ok = (np.isfinite(ranges) & (ranges > data.range_min + 0.02)
              & (ranges < min(SEEN_MAX_RANGE_M, data.range_max - 0.1)))
        if not ok.any():
            return

        x, y, yaw = self.odom['x'], self.odom['y'], self.odom['yaw']
        lidar_x = x + LIDAR_X_M * math.cos(yaw)
        lidar_y = y + LIDAR_X_M * math.sin(yaw)
        beam = yaw + LIDAR_YAW + angles[ok]
        px = lidar_x + ranges[ok] * np.cos(beam)
        py = lidar_y + ranges[ok] * np.sin(beam)
        far = np.hypot(px - x, py - y) > SEEN_IGNORE_RADIUS_M

        cols = np.floor((px[far] - self.map_origin_x) / self.plan_res).astype(int)
        rows = np.floor((py[far] - self.map_origin_y) / self.plan_res).astype(int)
        h, w = self.seen_hits.shape
        inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        np.add.at(self.seen_hits, (rows[inside], cols[inside]), 1)


    def replancb(self, data):
        '''
        Description:    Callback for the follower's replan request. The point is where the
                        eBot got blocked (NaN when unknown); it is marked as an obstacle.

        Args:
            data (PointStamped):    The blocking point in the map frame
        '''

        self.replan_point = (data.point.x, data.point.y)
        self.replan_pending = True


    # ==========================================================
    # Coordinate conversions
    # ==========================================================

    def map_to_grid(self, x, y):
        '''Converts map-frame (x, y) to grid (row, col). Returns None if outside.'''

        col = int(math.floor((x - self.map_origin_x) / self.map_resolution))
        row = int(math.floor((y - self.map_origin_y) / self.map_resolution))

        if row < 0 or row >= self.map_height or col < 0 or col >= self.map_width:
            return None

        return row, col

    def grid_to_map(self, row, col):
        '''Converts grid (row, col) to the centre of that cell in map-frame (x, y).'''

        if row < 0 or row >= self.map_height or col < 0 or col >= self.map_width:
            return None

        x = self.map_origin_x + (col + 0.5) * self.map_resolution
        y = self.map_origin_y + (row + 0.5) * self.map_resolution
        return x, y


    # ==========================================================
    # Obstacle inflation
    # ==========================================================

    def inflate_obstacles(self):
        '''Grows every occupied cell by inflation_radius_m using circular dilation.'''

        radius_cells = int(round(self.inflation_radius_m / self.map_resolution))

        self.get_logger().info(
            f"Inflating obstacles: {self.inflation_radius_m:.3f} m = {radius_cells} cells")

        occupied = (self.occupancy_array != 0)

        inflated = np.zeros(occupied.shape, dtype=np.uint8)

        for dy in range(-radius_cells, radius_cells + 1):
            max_dx = int(math.floor(math.sqrt(radius_cells * radius_cells - dy * dy)))

            for dx in range(-max_dx, max_dx + 1):

                if dy >= 0:
                    src_r0, src_r1 = 0, self.map_height - dy
                    dst_r0, dst_r1 = dy, self.map_height
                else:
                    src_r0, src_r1 = -dy, self.map_height
                    dst_r0, dst_r1 = 0, self.map_height + dy

                if dx >= 0:
                    src_c0, src_c1 = 0, self.map_width - dx
                    dst_c0, dst_c1 = dx, self.map_width
                else:
                    src_c0, src_c1 = -dx, self.map_width
                    dst_c0, dst_c1 = 0, self.map_width + dx

                inflated[dst_r0:dst_r1, dst_c0:dst_c1] |= occupied[src_r0:src_r1, src_c0:src_c1]

        self.inflated_grid = inflated

        blocked = int(np.count_nonzero(inflated))
        total = self.map_width * self.map_height

        self.get_logger().info(
            f"Inflation complete: {blocked}/{total} cells blocked "
            f"({blocked / total * 100.0:.1f}%)")


    # ==========================================================
    # Clearance-aware planning (Task 3B)
    # ==========================================================

    def build_clearance(self):
        '''Distance from every cell to the nearest mapped obstacle, full map and planning grid.'''

        occupied = (self.occupancy_array != 0)
        occupied[0, :] = True                         # the map edge counts as an obstacle
        occupied[-1, :] = True
        occupied[:, 0] = True
        occupied[:, -1] = True
        self.map_clearance = ndimage.distance_transform_edt(~occupied) * self.map_resolution

        f = PLAN_CELL_FACTOR
        h, w = self.map_height // f, self.map_width // f
        blocks = self.map_clearance[:h * f, :w * f].reshape(h, f, w, f)
        self.plan_clearance = blocks.min(axis=(1, 3))  # conservative: the block's worst cell
        self.plan_res = self.map_resolution * f
        self.seen_hits = np.zeros((h, w), dtype=np.int32)

        self.get_logger().info(
            f"Clearance field ready: planning grid {w}x{h} at {self.plan_res * 100:.1f} cm")

    def to_plan_cell(self, x, y):
        '''Map-frame (x, y) to a planning-grid (row, col), or None if outside.'''

        col = int(math.floor((x - self.map_origin_x) / self.plan_res))
        row = int(math.floor((y - self.map_origin_y) / self.plan_res))
        h, w = self.plan_clearance.shape
        if 0 <= row < h and 0 <= col < w:
            return row, col
        return None

    def plan_cell_centre(self, row, col):
        '''Planning-grid cell to the map-frame (x, y) of its centre.'''

        return (self.map_origin_x + (col + 0.5) * self.plan_res,
                self.map_origin_y + (row + 0.5) * self.plan_res)

    def seen_obstacles(self):
        '''Planning cells the LiDAR has returned from often enough to count as obstacles.'''

        counts = ndimage.uniform_filter(self.seen_hits.astype(float), size=3) * 9.0
        return counts >= SEEN_MIN_HITS

    def mark_virtual_obstacle(self, x, y):
        '''Marks a disc where the follower got blocked, so the replan goes around it.'''

        cell = self.to_plan_cell(x, y)
        if cell is None:
            return
        radius = int(math.ceil(VIRTUAL_OBSTACLE_RADIUS_M / self.plan_res))
        h, w = self.seen_hits.shape
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if dr * dr + dc * dc <= radius * radius:
                    r, c = cell[0] + dr, cell[1] + dc
                    if 0 <= r < h and 0 <= c < w:
                        self.seen_hits[r, c] += 10 * SEEN_MIN_HITS

    def clear_at(self, clear, x, y):
        '''Clearance (m) at a map-frame point on the planning grid; 0 outside.'''

        cell = self.to_plan_cell(x, y)
        return 0.0 if cell is None else float(clear[cell])

    def line_min_clearance(self, clear, p1, p2):
        '''Smallest planning-grid clearance along the straight segment p1 -> p2.'''

        length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        count = max(1, int(math.ceil(length / (0.5 * self.plan_res))))
        best = float('inf')
        for i in range(count + 1):
            t = i / count
            best = min(best, self.clear_at(clear, p1[0] + t * (p2[0] - p1[0]),
                                           p1[1] + t * (p2[1] - p1[1])))
        return best

    def plan_robust(self, start, end, use_seen, start_min=HARD_CLEARANCE_M):
        '''
        Description:    Plans the path with the largest clearance the map allows: finds the
                        bottleneck clearance (the largest radius at which start and goal are
                        still connected, up to MAX_CLEARANCE_M), runs A* restricted to it with
                        a cost that grows near obstacles, then shortcuts without lowering
                        the clearance anywhere.

        Args:
            start (tuple):    (x, y, yaw) where the step begins, in the map frame
            end (tuple):      (x, y, yaw) where the step ends, in the map frame
            use_seen (bool):  also avoid the obstacles the LiDAR has seen
            start_min (float): clearance the start itself needs (lower for mid-leg replans)

        Returns:
            list:             [(x, y), ...] from 'start' to 'end', or None
        '''

        label = 'map + LiDAR' if use_seen else 'map only'
        clear = self.plan_clearance
        if use_seen:
            seen = self.seen_obstacles()
            if seen.any():
                clear = np.minimum(clear, ndimage.distance_transform_edt(~seen) * self.plan_res)

        s_cell = self.to_plan_cell(start[0], start[1])
        g_cell = self.to_plan_cell(end[0], end[1])
        if s_cell is None or g_cell is None:
            self.get_logger().error(f"Planner ({label}): start or goal outside the map.")
            return None

        rows, cols = np.indices(clear.shape)
        relax = int(round(ENDPOINT_RELAX_M / self.plan_res))
        near = (((rows - s_cell[0]) ** 2 + (cols - s_cell[1]) ** 2 <= relax * relax)
                | ((rows - g_cell[0]) ** 2 + (cols - g_cell[1]) ** 2 <= relax * relax))
        base_ok = clear >= HARD_CLEARANCE_M
        start_zone = (rows - s_cell[0]) ** 2 + (cols - s_cell[1]) ** 2 <= relax * relax
        base_ok |= start_zone & (clear >= start_min)
        if not base_ok[s_cell] or not base_ok[g_cell]:
            self.get_logger().warn(
                f"Planner ({label}): start clearance {clear[s_cell]:.2f} m or goal clearance "
                f"{clear[g_cell]:.2f} m is below {HARD_CLEARANCE_M:.2f} m.")
            return None

        eight = np.ones((3, 3), dtype=bool)

        def connected(radius):
            labels, _ = ndimage.label((clear >= radius) | (near & base_ok), structure=eight)
            return labels[s_cell] != 0 and labels[s_cell] == labels[g_cell]

        if not connected(HARD_CLEARANCE_M):
            self.get_logger().warn(f"Planner ({label}): no route at {HARD_CLEARANCE_M:.2f} m clearance.")
            return None
        if connected(MAX_CLEARANCE_M):
            bottleneck = MAX_CLEARANCE_M
        else:
            lo, hi = HARD_CLEARANCE_M, MAX_CLEARANCE_M
            for _ in range(7):
                mid = 0.5 * (lo + hi)
                if connected(mid):
                    lo = mid
                else:
                    hi = mid
            bottleneck = lo
        keep = max(HARD_CLEARANCE_M, bottleneck - 0.02)

        free = (clear >= keep) | (near & base_ok)
        cells = self.astar_clearance(free, clear, s_cell, g_cell)
        if cells is None:
            self.get_logger().warn(f"Planner ({label}): A* found no path at {keep:.2f} m.")
            return None

        points = [self.plan_cell_centre(r, c) for r, c in cells]
        points[0] = (start[0], start[1])
        points[-1] = (end[0], end[1])
        points = self.smooth_path(points, clear)
        points = self.resample_path(points)

        if not self.path_is_valid(points, start_min):
            self.get_logger().warn(f"Planner ({label}): path failed the /map clearance check.")
            return None

        on_map = min(self.map_clearance[self.map_to_grid(x, y)] for x, y in points)
        on_all = min(self.clear_at(clear, x, y) for x, y in points[1:-1]) if len(points) > 2 else on_map
        self.get_logger().info(
            f"Planner ({label}): bottleneck {bottleneck:.2f} m, kept >= {keep:.2f} m away; "
            f"path {self.path_length(points):.2f} m, {len(points)} poses, closest mapped rock "
            f"{on_map:.2f} m, closest obstacle incl. LiDAR {on_all:.2f} m")
        return points

    def astar_clearance(self, free, clear, s_cell, g_cell):
        '''8-connected A* over 'free' cells; a step costs more the closer it runs to obstacles.'''

        h, w = free.shape
        weight = 1.0 + CLEARANCE_COST_GAIN * (
            (PREFERRED_CLEARANCE_M - np.minimum(clear, PREFERRED_CLEARANCE_M))
            / PREFERRED_CLEARANCE_M) ** 2
        g = np.full((h, w), np.inf)
        parent = np.full((h, w), -1, dtype=np.int64)
        closed = np.zeros((h, w), dtype=bool)
        g[s_cell] = 0.0
        heap = [(self.heuristic(s_cell, g_cell), 0.0, s_cell)]
        moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
                 (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0))]

        while heap:
            _, cost, cell = heapq.heappop(heap)
            if closed[cell]:
                continue
            closed[cell] = True
            if cell == g_cell:
                break
            r, c = cell
            for dr, dc, step in moves:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < h and 0 <= nc < w) or not free[nr, nc] or closed[nr, nc]:
                    continue
                if dr != 0 and dc != 0 and not (free[r, nc] and free[nr, c]):
                    continue                          # no corner cutting
                new_cost = cost + step * weight[nr, nc]
                if new_cost < g[nr, nc]:
                    g[nr, nc] = new_cost
                    parent[nr, nc] = r * w + c
                    heapq.heappush(heap, (new_cost + self.heuristic((nr, nc), g_cell),
                                          new_cost, (nr, nc)))

        if not closed[g_cell]:
            return None
        cells = [g_cell]
        while cells[-1] != s_cell:
            idx = parent[cells[-1]]
            cells.append((int(idx // w), int(idx % w)))
        cells.reverse()
        return cells

    def smooth_path(self, points, clear):
        '''Greedy shortcuts that never pass closer to an obstacle than the section they replace.'''

        cl = [self.clear_at(clear, x, y) for x, y in points]
        out = [points[0]]
        i = 0
        while i < len(points) - 1:
            best = i + 1
            section_min = cl[i + 1]
            for j in range(i + 2, len(points)):
                section_min = min(section_min, cl[j])
                floor = min(section_min, cl[i])
                if self.line_min_clearance(clear, points[i], points[j]) >= floor - 1e-6:
                    best = j
                else:
                    break
            out.append(points[best])
            i = best
        return out

    def path_is_valid(self, points, start_min=HARD_CLEARANCE_M):
        '''Task rule check on the full-resolution /map: no point or segment near an occupied cell.'''

        sx, sy = points[0]
        for i in range(len(points)):
            p2 = points[i]
            p1 = points[i - 1] if i > 0 else p2
            length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            count = max(1, int(math.ceil(length / self.map_resolution)))
            for k in range(count + 1):
                t = k / count
                x, y = p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])
                cell = self.map_to_grid(x, y)
                need = PATH_MIN_MAP_CLEARANCE_M
                if math.hypot(x - sx, y - sy) < ENDPOINT_RELAX_M:
                    need = min(need, start_min)
                if cell is None or self.map_clearance[cell] < need:
                    return False
        return True

    def with_run_in(self, start, end, use_seen, start_min):
        '''Plans to a point RUN_IN_M behind the goal along its yaw, then straight onto the goal.'''

        if math.hypot(end[0] - start[0], end[1] - start[1]) < 2.0 * RUN_IN_M:
            return None
        approach = (end[0] - RUN_IN_M * math.cos(end[2]),
                    end[1] - RUN_IN_M * math.sin(end[2]), end[2])
        points = self.plan_robust(start, approach, use_seen, start_min)
        if points is None:
            return None
        clear = self.plan_clearance
        if use_seen and self.seen_obstacles().any():
            clear = np.minimum(clear, ndimage.distance_transform_edt(~self.seen_obstacles()) * self.plan_res)
        if self.line_min_clearance(clear, approach, end) < HARD_CLEARANCE_M:
            return None
        points = self.resample_path(points + [(end[0], end[1])])
        if not self.path_is_valid(points, start_min):
            return None
        self.get_logger().info(f"Path ends with a {RUN_IN_M:.2f} m run-in along the goal's yaw.")
        return points

    def plan_step(self, start, end, start_min=HARD_CLEARANCE_M):
        '''Map + LiDAR first, then map only, then the original 0.30 m-inflation A*.
        Each first tries a path that ends with a straight run-in along the goal's yaw.'''

        points = None
        for use_seen in (True, False):
            points = self.with_run_in(start, end, use_seen, start_min)
            if points is None:
                points = self.plan_robust(start, end, use_seen, start_min)
            if points is not None:
                break
        if points is None:
            self.get_logger().warn("Falling back to the original shortest-path planner.")
            if not self.inflation_done:                  # slow, so only built when needed
                self.inflate_obstacles()
                self.inflation_done = True
            points = self.plan_path(start, end)
        return points


    # ==========================================================
    # A* planner
    # ==========================================================

    def heuristic(self, cell, goal):
        '''Octile-distance heuristic for 8-connected grids.'''

        dx = abs(goal[1] - cell[1])
        dy = abs(goal[0] - cell[0])
        return dx + dy + (math.sqrt(2.0) - 2.0) * min(dx, dy)

    def plan_path(self, start, end):
        '''
        Description:    Plans a path from 'start' to 'end' that stays clear of every rock.

        Args:
            start (tuple):    (x, y, yaw) where the step begins, in the map frame
            end (tuple):      (x, y, yaw) where the step ends, in the map frame

        Returns:
            list:             [(x, y), ...] from 'start' to 'end', or None if no path was found
        '''

        start_cell = self.map_to_grid(start[0], start[1])
        goal_cell = self.map_to_grid(end[0], end[1])

        if start_cell is None:
            self.get_logger().error("A*: start outside map.")
            return None

        if goal_cell is None:
            self.get_logger().error("A*: goal outside map.")
            return None

        self.get_logger().info(
            f"A* search: start grid ({start_cell[0]}, {start_cell[1]}) "
            f"-> goal grid ({goal_cell[0]}, {goal_cell[1]})")

        # Fixed task endpoints must remain exact and must not be forced through
        # the inflated obstacle map.
        if self.inflated_grid[start_cell[0], start_cell[1]] != 0:
            self.get_logger().error(
                "A*: required start pose is inside the inflated obstacle map.")
            return None

        if self.inflated_grid[goal_cell[0], goal_cell[1]] != 0:
            self.get_logger().error(
                "A*: required goal pose is inside the inflated obstacle map.")
            return None

        # A* open set
        open_heap = []
        heapq.heappush(open_heap, (self.heuristic(start_cell, goal_cell), 0.0, start_cell))

        g_score = {start_cell: 0.0}
        parent = {}
        expanded = 0

        neighbors = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
        ]

        found = False

        while open_heap:
            current_f, current_g, current = heapq.heappop(open_heap)

            if current_g > g_score.get(current, float('inf')):
                continue

            expanded += 1

            if current == goal_cell:
                found = True
                break

            cr, cc = current

            for dr, dc, cost in neighbors:
                nr, nc = cr + dr, cc + dc

                if nr < 0 or nr >= self.map_height or nc < 0 or nc >= self.map_width:
                    continue

                if self.inflated_grid[nr, nc] != 0:
                    continue

                # Prevent diagonal corner cutting
                if dr != 0 and dc != 0:
                    if self.inflated_grid[cr, nc] != 0 or self.inflated_grid[nr, cc] != 0:
                        continue

                next_cell = (nr, nc)
                tentative_g = current_g + cost

                if tentative_g < g_score.get(next_cell, float('inf')):
                    g_score[next_cell] = tentative_g
                    parent[next_cell] = current
                    f = tentative_g + self.heuristic(next_cell, goal_cell)
                    heapq.heappush(open_heap, (f, tentative_g, next_cell))

        if not found:
            self.get_logger().error("A*: no path found.")
            return None

        # Reconstruct grid path
        grid_path = []
        node = goal_cell
        while node != start_cell:
            grid_path.append(node)
            node = parent[node]
        grid_path.append(start_cell)
        grid_path.reverse()

        raw_length = sum(
            math.hypot(grid_path[i][0] - grid_path[i-1][0],
                       grid_path[i][1] - grid_path[i-1][1]) * self.map_resolution
            for i in range(1, len(grid_path))
        )

        self.get_logger().info(
            f"A* done: {len(grid_path)} cells, {expanded} expanded, "
            f"raw length {raw_length:.3f} m")

        # Keep the complete grid path.  Aggressive line-of-sight pruning can
        # produce a segment that is valid at its endpoints but clips an
        # inflated obstacle between grid cells.
        simplified_grid = grid_path

        # Convert to map coordinates
        simplified_points = []
        for row, col in simplified_grid:
            pt = self.grid_to_map(row, col)
            if pt is None:
                return None
            simplified_points.append(pt)

        # Force exact start/end positions
        simplified_points[0] = (start[0], start[1])
        simplified_points[-1] = (end[0], end[1])

        # Verify simplified path is collision-free
        if not self.verify_path_segments(simplified_points):
            self.get_logger().error("Simplified path crosses an obstacle.")
            return None

        # Resample for smooth following
        resampled = self.resample_path(simplified_points)

        # The published path must remain collision-free after resampling.
        if not self.verify_resampled_path(resampled):
            self.get_logger().error("Resampled path is not collision-free.")
            return None

        # Verify exact endpoints
        if (math.hypot(resampled[0][0] - start[0], resampled[0][1] - start[1]) > 1e-9 or
                math.hypot(resampled[-1][0] - end[0], resampled[-1][1] - end[1]) > 1e-9):
            self.get_logger().error("Endpoint mismatch after resampling.")
            return None

        final_length = self.path_length(resampled)

        self.get_logger().info(
            f"Path ready: {len(simplified_grid)} simplified -> "
            f"{len(resampled)} resampled waypoints, length {final_length:.3f} m")

        return resampled


    # ==========================================================
    # Line-of-sight and path simplification
    # ==========================================================

    def line_is_free(self, p1, p2):
        '''Checks if the straight line between two grid cells is free in the inflated grid.'''

        r1, c1 = p1
        r2, c2 = p2
        dr, dc = r2 - r1, c2 - c1
        count = max(abs(dr), abs(dc))

        if count == 0:
            return self.inflated_grid[r1, c1] == 0

        for i in range(count + 1):
            t = i / count
            row = int(round(r1 + t * dr))
            col = int(round(c1 + t * dc))
            if row < 0 or row >= self.map_height or col < 0 or col >= self.map_width:
                return False
            if self.inflated_grid[row, col] != 0:
                return False

        return True

    def simplify_grid_path(self, grid_path):
        '''Removes redundant waypoints using greedy line-of-sight pruning.'''

        simplified = [grid_path[0]]
        current_idx = 0

        while current_idx < len(grid_path) - 1:
            farthest = current_idx + 1

            for candidate in range(current_idx + 2, len(grid_path)):
                if self.line_is_free(grid_path[current_idx], grid_path[candidate]):
                    farthest = candidate
                else:
                    break

            simplified.append(grid_path[farthest])
            current_idx = farthest

        return simplified

    def verify_path_segments(self, points):
        '''Verifies every segment of a map-coordinate path is free in the inflated grid.'''

        for i in range(1, len(points)):
            c1 = self.map_to_grid(points[i-1][0], points[i-1][1])
            c2 = self.map_to_grid(points[i][0], points[i][1])
            if c1 is None or c2 is None:
                return False
            if not self.line_is_free(c1, c2):
                return False

        return True


    # ==========================================================
    # Resampling
    # ==========================================================

    def resample_path(self, points):
        '''Resamples path so consecutive waypoints are at most resample_spacing_m apart.'''

        resampled = [points[0]]

        for i in range(1, len(points)):
            x1, y1 = points[i - 1]
            x2, y2 = points[i]
            dx, dy = x2 - x1, y2 - y1
            seg_len = math.hypot(dx, dy)

            if seg_len <= 1e-9:
                continue

            intervals = max(1, int(math.ceil(seg_len / self.resample_spacing_m)))

            for j in range(1, intervals + 1):
                ratio = j / intervals
                x = x1 + ratio * dx
                y = y1 + ratio * dy
                if j == intervals:
                    x, y = x2, y2
                resampled.append((x, y))

        return resampled

    def verify_resampled_path(self, points):
        '''Verifies every point and every segment of the resampled path is free.'''

        for pt in points:
            cell = self.map_to_grid(pt[0], pt[1])
            if cell is None:
                return False
            if self.inflated_grid[cell[0], cell[1]] != 0:
                return False

        for i in range(1, len(points)):
            c1 = self.map_to_grid(points[i-1][0], points[i-1][1])
            c2 = self.map_to_grid(points[i][0], points[i][1])
            if not self.line_is_free(c1, c2):
                return False

        return True


    # ==========================================================
    # Utilities
    # ==========================================================

    def path_length(self, points):
        '''Returns the total Euclidean length of a list of (x, y) points.'''

        return sum(
            math.hypot(points[i][0] - points[i-1][0], points[i][1] - points[i-1][1])
            for i in range(1, len(points))
        )

    def wrap_angle(self, angle):
        '''Wraps an angle to [-pi, pi].'''
        return math.atan2(math.sin(angle), math.cos(angle))


    # ==========================================================
    # Publish path
    # ==========================================================

    def publish_path(self, points, start, end):
        '''
        Description:    Publishes 'points' on /ebot_path as a nav_msgs/Path.

        Args:
            points (list):    [(x, y), ...] as returned by plan_path()
            start (tuple):    (x, y, yaw) where the step begins
            end (tuple):      (x, y, yaw) where the step ends
        '''

        path = Path()
        path.header.frame_id = map_frame
        path.header.stamp = self.get_clock().now().to_msg()

        for i, (x, y) in enumerate(points):
            pose = PoseStamped()
            pose.header.frame_id = map_frame
            pose.header.stamp = path.header.stamp
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = 0.0

            # Orientation: first pose gets start yaw, last gets end yaw,
            # intermediate poses face along the path direction.
            if i == 0:
                yaw = start[2]
            elif i == len(points) - 1:
                yaw = end[2]
            else:
                yaw = math.atan2(
                    points[i + 1][1] - points[i - 1][1],
                    points[i + 1][0] - points[i - 1][0])

            pose.pose.orientation.x = 0.0
            pose.pose.orientation.y = 0.0
            pose.pose.orientation.z = math.sin(yaw / 2.0)
            pose.pose.orientation.w = math.cos(yaw / 2.0)

            path.poses.append(pose)

        self.path_pub.publish(path)

        self.get_logger().info(
            f"Published path: {len(path.poses)} poses, "
            f"({start[0]:.2f},{start[1]:.2f}) -> ({end[0]:.2f},{end[1]:.2f})")


    # ==========================================================
    # Arrival check
    # ==========================================================

    def averaged_pose(self):
        '''Mean (x, y, yaw) over the odometry window: the raw pose jitters by centimetres.'''

        hist = list(self.odom_hist)
        x = sum(h[1] for h in hist) / len(hist)
        y = sum(h[2] for h in hist) / len(hist)
        yaw = math.atan2(sum(math.sin(h[3]) for h in hist), sum(math.cos(h[3]) for h in hist))
        return x, y, yaw

    def is_still(self):
        '''
        Standing still, judged from position: the first and second halves of the window
        average to the same pose. The odometry twist is too noisy to use.
        '''

        hist = list(self.odom_hist)
        if len(hist) < 10 or hist[-1][0] - hist[0][0] < 0.8 * STILL_WINDOW_S:
            return False
        half = len(hist) // 2
        a, b = hist[:half], hist[half:]
        ax, ay = sum(h[1] for h in a) / len(a), sum(h[2] for h in a) / len(a)
        bx, by = sum(h[1] for h in b) / len(b), sum(h[2] for h in b) / len(b)
        ayaw = math.atan2(sum(math.sin(h[3]) for h in a), sum(math.cos(h[3]) for h in a))
        byaw = math.atan2(sum(math.sin(h[3]) for h in b), sum(math.cos(h[3]) for h in b))
        return (math.hypot(bx - ax, by - ay) <= STILL_MAX_MOVE_M
                and abs(self.wrap_angle(byaw - ayaw)) <= STILL_MAX_TURN_RAD)

    def check_arrival(self, target):
        '''
        Returns True when the eBot is within tolerance of the target pose and standing still.
        target is (x, y, yaw).
        '''

        if self.odom is None or not self.odom_hist:
            return False

        x, y, yaw = self.averaged_pose()
        pos_err = math.hypot(target[0] - x, target[1] - y)
        yaw_err = abs(self.wrap_angle(target[2] - yaw))

        return (pos_err <= self.position_tolerance
                and yaw_err <= self.yaw_tolerance
                and self.is_still())


    # ==========================================================
    # Ore package service
    # ==========================================================

    def request_ore_package(self):
        '''
        Description:    Calls /spawn_ore_package once the eBot stands still on the ore drop pose.
        '''

        if self.ore_requested:
            return

        if not self.spawn_client.service_is_ready():
            self.get_logger().warn("Waiting for /spawn_ore_package service...")
            return

        self.get_logger().info("Calling /spawn_ore_package...")
        self.ore_future = self.spawn_client.call_async(Trigger.Request())
        self.ore_requested = True
        self.state = 'ORE_PENDING'


    # ==========================================================
    # Replanning on request
    # ==========================================================

    def replan_from_here(self, end):
        '''
        Description:    The follower is blocked and has backed off: mark where it got
                        blocked and plan from the current pose to the step's end. Such a path
                        is published after the eBot moved off, so this leg's path-following
                        may no longer score - but the run goes on instead of standing still.

        Args:
            end (tuple):    (x, y, yaw) the current step must reach
        '''

        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last_replan_t < REPLAN_MIN_INTERVAL_S:
            return
        self.replan_pending = False
        if self.replans_this_step >= MAX_REPLANS_PER_STEP:
            self.get_logger().error(
                f"Step {self.step + 1}: {MAX_REPLANS_PER_STEP} replans used; keeping the current path.")
            return
        self.last_replan_t = now
        self.replans_this_step += 1

        bx, by = self.replan_point if self.replan_point else (float('nan'), float('nan'))
        if math.isfinite(bx) and math.isfinite(by):
            self.mark_virtual_obstacle(bx, by)
        x, y, yaw = self.averaged_pose()
        self.get_logger().warn(
            f"Step {self.step + 1}: follower blocked near ({bx:.2f},{by:.2f}); replanning from "
            f"({x:.2f},{y:.2f}) (replan {self.replans_this_step}/{MAX_REPLANS_PER_STEP})")
        points = self.plan_step((x, y, yaw), end, REPLAN_START_MIN_M)
        if points is None:
            self.get_logger().error("Replan failed; the follower keeps its current path.")
            return
        self.publish_path(points, (x, y, yaw), end)


    # ==========================================================
    # Main state machine
    # ==========================================================

    def process_planning(self):
        '''
        Description:    Timer function used to plan, publish and request, step by step.

        State machine:
            PLAN        -> plan + publish path for current step
            FOLLOW      -> wait for follower to reach the step's end pose
            ORE_WAIT    -> standing at ore drop, ready to call the service (steps 1 and 3)
            ORE_PENDING -> service called, waiting for the future
            DONE        -> all five steps finished
        '''

        # Return early until the map, its clearance field and odometry have all arrived.
        if self.grid is None or self.odom is None or self.plan_clearance is None:
            return

        # All steps done
        if self.state == 'DONE':
            return

        # ----------------------------------------------------------
        # PLAN: plan and publish the path for the current step
        # ----------------------------------------------------------
        if self.state == 'PLAN':
            start, end = steps[self.step]

            self.get_logger().info(
                f"===== STEP {self.step + 1}/{len(steps)}: "
                f"({start[0]:.1f},{start[1]:.1f}) -> ({end[0]:.1f},{end[1]:.1f}) =====")

            points = self.plan_step(start, end)

            if points is None:
                self.get_logger().error(f"Step {self.step + 1}: planning failed, will retry.")
                return

            self.replans_this_step = 0
            self.replan_pending = False

            self.publish_path(points, start, end)
            self.step_path_published = True
            self.state = 'FOLLOW'

            self.get_logger().info(f"Step {self.step + 1} path published. Waiting for follower...")
            return

        # ----------------------------------------------------------
        # FOLLOW: wait for the follower to finish this step
        # ----------------------------------------------------------
        # ----------------------------------------------------------
        # FOLLOW: wait for the follower to finish this step
        # ----------------------------------------------------------
        if self.state == 'FOLLOW':
            _, end = steps[self.step]

            if self.replan_pending:
                self.replan_from_here(end)

            if self.check_arrival(end):
                self.get_logger().info(
                    f"===== STEP {self.step + 1} ARRIVED: "
                    f"pos=({self.odom['x']:.3f},{self.odom['y']:.3f}), "
                    f"yaw={self.odom['yaw']:.3f} =====")

                self.state = 'SETTLE'
                self.settle_start_time = self.get_clock().now()
            return

        # ----------------------------------------------------------
        # SETTLE: wait 1.5 seconds for absolute halt
        # ----------------------------------------------------------
        if self.state == 'SETTLE':
            elapsed = (self.get_clock().now() - self.settle_start_time).nanoseconds / 1e9
            if elapsed < 1.5:
                return

            _, end = steps[self.step]
            if end == ore_drop_pose:
                # At the ore drop: request an ore package before moving on
                self.state = 'ORE_WAIT'
                self.get_logger().info("Waiting to request ore package...")
            elif end == handover_pose:
                # The eBot must remain stopped beside the arm until the package
                # has been lifted clear of its deck.
                self.state = 'WAIT_HANDOVER'
                self.get_logger().info("Waiting for arm to remove the package...")
            else:
                # Back home: mission complete
                self.state = 'DONE'
                self.get_logger().info("===== MISSION COMPLETE =====")

            return

        if self.state == 'WAIT_HANDOVER':
            if self.package_removed:
                self.step += 1
                self.step_path_published = False
                self.state = 'PLAN'
                self.get_logger().info(f"Package removed; proceeding to step {self.step + 1}.")
            return

        # ----------------------------------------------------------
        # ORE_WAIT: standing at ore drop, ready to call the service
        # ----------------------------------------------------------
        if self.state == 'ORE_WAIT':
            if self.check_arrival(ore_drop_pose):
                self.request_ore_package()
            return

        # ----------------------------------------------------------
        # ORE_PENDING: service called, waiting for the result
        # ----------------------------------------------------------
        if self.state == 'ORE_PENDING':
            if self.ore_future is None or not self.ore_future.done():
                return

            try:
                response = self.ore_future.result()
            except Exception as e:
                self.get_logger().error(f"/spawn_ore_package exception: {e}")
                # Retry
                self.ore_requested = False
                self.ore_future = None
                self.state = 'ORE_WAIT'
                return

            self.get_logger().info(
                f"Ore service: success={response.success}, message='{response.message}'")

            if response.success:
                self.step += 1
                self.get_logger().info(f"Ore package spawned. Proceeding to step {self.step + 1}...")
                # Reset for this package: its removal and the next request are new events
                self.package_removed = False
                self.ore_requested = False
                self.ore_future = None
                self.step_path_published = False
                self.state = 'PLAN'
            else:
                self.get_logger().warn("Ore service returned failure, retrying...")
                self.ore_requested = False
                self.ore_future = None
                self.state = 'ORE_WAIT'

            return


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ebot_planner class to perform its task
    '''

    rclpy.init(args=sys.argv)
    process = rclpy.create_node('ebot_planner_process')
    process.get_logger().info('Node created: eBot planner process')
    node = None
    try:
        node = ebot_planner()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass                                    # Ctrl+C: exit cleanly (the evaluator waits for it)
    finally:
        # ros2 launch forwards a second SIGINT; ignore it so cleanup finishes.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':

    main()
