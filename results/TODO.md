# Outstanding results

Format spec is in `results/README.md`. Produce the files yourself rather than copying
them from someone else, so the repository shows the code reproduces.

## Divyaraj Nakum: Python reference simulation

```bash
pip install -r requirements.txt
cd coverage && python3 -m pytest -q       # expect 8 passed
python3 sim_python.py                     # about 5 minutes
```

Writes into `results/`:

| file | experiment |
|---|---|
| `exp1_static_known.png`, `exp1.npz` | frozen known density |
| `exp2_tracking.png`, `exp2.npz`, `exp2_seeds.npz` | drifting plume vs both baselines |
| `exp3_static_unknown.png`, `exp3.npz` | unknown static field |
| `exp4_memory_tradeoff.png`, `exp4.npz` | estimator memory sweep |
| `exp5_safety.png`, `exp5.npz` | safety filter stress test |
| `val_*.png`, `val_metrics.npz` | cross-platform metric comparison |

Sanity check before committing: `exp2_seeds.npz` should give learned about 0.081,
uniform about 0.103, oracle about 0.074. If learned is above uniform, something is wrong,
so stop and say so rather than committing it.

```bash
git pull --rebase
git add results/
git commit -m "Add Python simulation results"
git push
```

## Tarunya Prasad: Robotarium simulator and hardware

Simulator, about one minute:
```bash
git clone https://github.com/robotarium/robotarium_python_simulator
pip install -e robotarium_python_simulator
cd robotarium && python3 run_robotarium_study.py
```
Copy its output into `results/robotarium_sim/`. Expect learned about 0.081,
uniform about 0.094, oracle about 0.074.

Hardware, after the run returns:
```bash
python3 parse_hardware_log.py log.txt
python3 analyze_validation.py --robotarium hardware_run --out hardware_validation
```
Put `log.txt`, `hardware_run/` and `hardware_validation/` into `results/robotarium_hw/`,
and the compressed video at `media/robotarium_hardware.mp4`:
```bash
ffmpeg -i raw.mp4 -vcodec libx264 -crf 28 -preset veryfast -vf "scale=1280:-2" -an \
  media/robotarium_hardware.mp4
```

```bash
git pull --rebase
git add results/robotarium_sim results/robotarium_hw media/
git commit -m "Add Robotarium simulator and hardware results"
git push
```

## Rules

- Only touch your own folder. Nobody edits files outside it, so there is nothing to conflict on.
- `git pull --rebase` before every push.
- No file over 40 MB: `find . -path ./.git -prune -o -type f -size +40M -print`
- Keep the filenames exactly as specified; the report points at these paths.
