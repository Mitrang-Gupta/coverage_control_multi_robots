"""Generates worlds/arena.sdf: a 3D environmental-monitoring site (UNTESTED in Gazebo).
Run from the package root:  python3 tools/make_world.py"""
import colorsys, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'coverage_control'))
from field import PlumeField

N = 8
plume = PlumeField(drift=True, seed=7)
xs, ys = [-1.2, -0.4, 0.4, 1.2], [-0.5, 0.5]


def mat(r, g, b, a=1.0):
    return (f"<material><ambient>{r} {g} {b} {a}</ambient><diffuse>{r} {g} {b} {a}</diffuse>"
            f"<specular>0.1 0.1 0.1 1</specular></material>")


def box(name, pose, size, rgb, a=1.0, collide=True):
    col = f'<collision name="c"><geometry><box><size>{size}</size></box></geometry></collision>' if collide else ''
    return (f'<model name="{name}"><static>true</static><pose>{pose} 0 0 0</pose><link name="l">{col}'
            f'<visual name="v"><geometry><box><size>{size}</size></box></geometry>{mat(*rgb, a)}'
            f'<transparency>{1 - a}</transparency></visual></link></model>\n')


def cyl(name, pose, r, h, rgb, a=1.0):
    return (f'<model name="{name}"><static>true</static><pose>{pose} 0 0 0</pose><link name="l">'
            f'<visual name="v"><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry>'
            f'{mat(*rgb, a)}<transparency>{1 - a}</transparency></visual></link></model>\n')


s = []
# ---- ground, grass surround, walls
s.append(box('ground', '0 0 -0.01', '8 6 0.02', (0.30, 0.42, 0.22)))                     # grass terrain
s.append(box('arena_floor', '0 0 0.001', '3.2 2.0 0.002', (0.55, 0.50, 0.42)))           # monitored soil
for i, (x, y, sx, sy) in enumerate([(0, 1.03, 3.26, 0.06), (0, -1.03, 3.26, 0.06),
                                    (1.63, 0, 0.06, 2.0), (-1.63, 0, 0.06, 2.0)]):
    s.append(box(f'wall{i}', f'{x} {y} 0.04', f'{sx} {sy} 0.08', (0.85, 0.85, 0.85)))
# ---- lake (to protect) and scenery
s.append(cyl('lake', '-2.2 -1.3 0.003', 0.7, 0.006, (0.15, 0.35, 0.65)))
s.append(box('factory', '2.35 0.6 0.25', '0.7 0.6 0.5', (0.55, 0.55, 0.6)))
s.append(cyl('chimney1', '2.5 0.6 0.65', 0.07, 0.8, (0.45, 0.2, 0.2)))
s.append(cyl('chimney2', '2.25 0.6 0.6', 0.06, 0.7, (0.45, 0.2, 0.2)))
for k, (x, y) in enumerate([(-2.4, 1.2), (-1.8, 1.9), (2.2, -1.5), (2.8, -0.6), (0.5, 2.2), (-0.8, -2.3)]):
    s.append(cyl(f'trunk{k}', f'{x} {y} 0.1', 0.03, 0.2, (0.35, 0.22, 0.1)))
    s.append(cyl(f'crown{k}', f'{x} {y} 0.3', 0.16, 0.3, (0.1, 0.4, 0.15)))

# ---- plume: translucent ground-hugging ellipsoid shells, driven by VelocityControl from the node
for j, b in enumerate(plume.blobs):
    c = plume.centers(0.0)[j]
    sg = b['s']
    shells = ''
    for fac, alpha, rgb in [(0.8, 0.50, (0.95, 0.15, 0.05)), (1.4, 0.28, (0.95, 0.45, 0.05)),
                            (2.0, 0.14, (0.95, 0.75, 0.1))]:
        r = fac * sg * (0.6 + 0.4 * b['A'])
        shells += (f'<visual name="v{fac}"><geometry><ellipsoid><radii>{r} {r} 0.10</radii></ellipsoid></geometry>'
                   f'{mat(*rgb, alpha)}<transparency>{1 - alpha}</transparency></visual>')
    s.append(f'<model name="plume{j}"><pose>{c[0]} {c[1]} 0.05 0 0 0</pose><link name="l"><gravity>false</gravity>'
             f'<inertial><mass>0.1</mass></inertial>{shells}</link>'
             '<plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl"/>'
             f'<plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">'
             f'<odom_frame>odomp{j}</odom_frame><robot_base_frame>plume{j}</robot_base_frame><dimensions>2</dimensions>'
             '</plugin></model>\n')

# ---- robots: coloured body, white mast, sensor dome, translucent sensing-footprint disc (r = 0.2 m)
for i in range(N):
    x, y = xs[i % 4], ys[i // 4]
    r, g, b = colorsys.hsv_to_rgb(i / N, 0.75, 0.95)
    s.append(f'''<model name="r{i}"><pose>{x} {y} 0.03 0 0 0</pose><link name="base"><inertial><mass>0.5</mass></inertial>
<collision name="c"><geometry><cylinder><radius>0.055</radius><length>0.06</length></cylinder></geometry></collision>
<visual name="body"><geometry><cylinder><radius>0.055</radius><length>0.06</length></cylinder></geometry>{mat(r, g, b)}</visual>
<visual name="mast"><pose>0 0 0.07 0 0 0</pose><geometry><cylinder><radius>0.008</radius><length>0.08</length></cylinder></geometry>{mat(1, 1, 1)}</visual>
<visual name="dome"><pose>0 0 0.12 0 0 0</pose><geometry><sphere><radius>0.02</radius></sphere></geometry>{mat(0.1, 0.1, 0.1)}</visual>
<visual name="footprint"><pose>0 0 -0.028 0 0 0</pose><geometry><cylinder><radius>0.2</radius><length>0.002</length></cylinder></geometry>
{mat(0.2, 0.7, 1.0, 0.18)}<transparency>0.82</transparency></visual>
</link>
<plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl"/>
<plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
<odom_frame>odom{i}</odom_frame><robot_base_frame>r{i}</robot_base_frame><dimensions>2</dimensions></plugin>
</model>
''')

world = f'''<?xml version="1.0"?>
<!-- GENERATED by tools/make_world.py. UNTESTED. 3.2 x 2.0 m monitored site matching the Robotarium arena. -->
<sdf version="1.9"><world name="arena">
<physics type="ode"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor></physics>
<plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
<plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
<plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
<scene><ambient>0.55 0.6 0.7 1</ambient><background>0.55 0.75 0.95 1</background><shadows>true</shadows></scene>
<light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>0 0 5 0 0 0</pose>
<diffuse>0.9 0.85 0.8 1</diffuse><specular>0.3 0.3 0.3 1</specular><direction>-0.4 0.3 -1</direction></light>
{''.join(s)}
</world></sdf>
'''
out = os.path.join(os.path.dirname(__file__), '..', 'worlds', 'arena.sdf')
open(out, 'w').write(world)
print('wrote', os.path.abspath(out))
