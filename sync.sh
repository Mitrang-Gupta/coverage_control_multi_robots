#!/usr/bin/env bash
# coverage/core.py and coverage/field.py are the single source of truth. The Gazebo package
# needs its own copies (colcon installs the package directory) and the Robotarium needs a
# single concatenated file. This script regenerates both. Run it after editing the algorithm.
set -e
cd "$(dirname "$0")"
cp coverage/core.py coverage/field.py gazebo/src/coverage_control/coverage_control/
(cd coverage && python3 build_submission.py)
cp coverage/robotarium_submit.py robotarium/
echo "synced: gazebo package + robotarium/robotarium_submit.py"
