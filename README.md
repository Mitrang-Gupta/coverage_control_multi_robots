# Adaptive multi-robot coverage control of a drifting pollutant plume

Eight ground robots monitor a pollutant plume whose concentration field is **unknown in
advance and moving**. They learn the field online from short-range noisy readings,
concentrate where the concentration is high, keep following it as it drifts, and never
collide. The same algorithm runs in three places: a Python reference simulation, a ROS 2 /
Gazebo world, and the Georgia Tech Robotarium (simulator and real robots).

MAE 598 Multi-Robot Systems, Arizona State University, Fall 2026.

![tracking](results/exp2_tracking.png)

## Results

Mean coverage cost `H` over the second half of each run, scored against the **true** field
the robots never observe. `uniform` never learns; `oracle` is given the true field at every
instant and is not achievable by any causal estimator. *Gap* is the fraction of the
uniform-to-oracle interval that online learning recovers.

| platform | learned | uniform | oracle | gap |
|---|---|---|---|---|
| Python simulation, 3 seeds, 150 s | **0.0812** | 0.1030 | 0.0736 | 0.74 |
| Held out, 8 plumes unseen during tuning | **0.1235** | 0.1595 | 0.1116 | 0.75 (wins 8/8) |
| Robotarium simulator, 3030 iterations | **0.0815** | 0.0937 | 0.0735 | 0.62 |
| Gazebo, 183 s | **0.0873** | 0.1027 | 0.0745 | 0.55 |
| Robotarium hardware | *pending* | | | |

Minimum inter-robot separation stayed above the 0.15 m safety distance on every run. Under
an adversarial disturbance the safety filter held exactly 0.150 m where the unfiltered
controller reached 0.019 m, well inside the 0.11 m robot diameter.

## Method

- **Coverage.** Each robot moves toward the density-weighted centroid of its Voronoi cell,
  `u = -k(p - C)`, speed limited. Minimising the locational cost `H = ∫ min_i |q-p_i|² φ(q) dq`.
- **Estimation.** Random Fourier features with recursive least squares and *time-based*
  forgetting (`λ = exp(-Δt/τ)`, `τ = 1.5 s`), so the estimator behaves identically at the
  0.033 s Robotarium rate and the 0.05 s simulation rate.
- **Density actually used.** Learned estimate, plus a positive floor so every cell has mass,
  plus an exploration bonus on cells nobody visited recently, then low-pass filtered in time.
- **Safety.** A pairwise control-barrier-function filter enforcing `|p_i - p_j| ≥ 0.15 m`.

Two design findings worth highlighting:

**Short memory beats accurate mapping.** Sweeping the estimator memory shows the two regimes
are won at opposite ends: unlimited memory maps a *static* field ~10x more accurately
(error 0.025 vs 0.280) and is the *worst* choice for a *moving* one (H 0.0946 vs 0.0814).
Since the mission metric is coverage of a drifting plume, the design takes the short memory
and the estimator is a tracker, not a map-builder.

![memory tradeoff](results/exp4_memory_tradeoff.png)

**Speed limiting must use a common scale factor.** The barrier condition is enforced before
the speed limit. Rescaling each robot by its *own* factor can violate the constraint just
enforced; a single factor `α ∈ [0,1]` shared by all robots provably preserves it. An earlier
version scaled per robot and violated the barrier condition in randomised tests.

## Layout

```
coverage/     source of truth: algorithm, virtual plume, experiments, unit tests
robotarium/   single-file submission, the simulator study script, and the log parser
gazebo/src/   ROS 2 package (world generator, node, launch, status window)
analysis/     recomputes metrics and baselines from any platform's logged positions
results/      figures and .npz logs from every experiment (see results/README.md)
media/        videos (compress before committing; GitHub rejects files over 100 MB)
sync.sh       regenerates the Gazebo copies and the single-file submission
```

## Reproduce

```bash
pip install -r requirements.txt

cd coverage && python3 -m pytest -q      # 8 unit tests
python3 sim_python.py                    # all experiments -> results/
```

Robotarium simulator study (learned vs uniform vs oracle, ~1 min):

```bash
git clone https://github.com/robotarium/robotarium_python_simulator
pip install -e robotarium_python_simulator
cd robotarium && python3 run_robotarium_study.py
```

Gazebo (ROS 2 Jazzy + Gazebo Harmonic):

```bash
mkdir -p ~/ros2_ws && cp -r gazebo/src ~/ros2_ws/
cd ~/ros2_ws && colcon build && source install/setup.bash
ros2 launch coverage_control coverage.launch.py headless:=true duration:=240
```

Score any logged run against both baselines:

```bash
cd analysis
python3 analyze_validation.py --gazebo <run.npz>
python3 analyze_validation.py --robotarium <dir with coverage_positions.npy, coverage_time.npy>
```

## Honest limitations

- **The plume is virtual on every platform, hardware included.** Robot motion and geometry
  are physical; concentration readings are evaluations of the analytic field plus synthetic
  noise. This validates the coordination and estimation loop, not a chemical sensor.
- **Execution is centralised.** Cells, centroids and the parameter vector are computed from
  all robots' data in one process. A distributed version would need neighbour-only cells and
  consensus on the estimator.
- **The estimator does not build a global map.** With 8 robots and a 0.2 m sensing radius,
  81% of the arena is ever sampled and the rest never is.
- **Whole-arena covering radius is worse than uniform** (0.787 m vs 0.612 m). This is a
  property of the objective, not a defect: the oracle is worse still (0.808 m). On the plume
  core, which is what the mission cares about, the ordering is as expected.
- **Hardware is a single run.** The multi-seed and held-out studies carry the averages.

## Credits

Built on the [Robotarium Python simulator](https://github.com/robotarium/robotarium_python_simulator).
Method follows Lloyd/centroidal coverage (Cortés, Martínez, Karataş & Bullo 2004), adaptive
coverage (Schwager, Rus & Slotine 2009), random Fourier features (Rahimi & Recht 2007), and
control barrier functions (Ames, Xu, Grizzle & Tabuada 2017).

Team: Tarunya Prasad, Mitrang Gupta, Divyaraj Nakum.

Repository ownership: Mitrang Gupta (algorithm, Gazebo package, analysis tooling),
Divyaraj Nakum (Python simulation results), Tarunya Prasad (Robotarium simulator and
hardware experiments and their results).

Code in this repository was written with AI assistance (Claude) and reviewed and validated by
the authors.
