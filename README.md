# Point-to-Point Navigation among Obstacles: APF-SMC vs PPO

EL4033 Robotics group project, 2026/2027-I, Institut Teknologi Bandung.

A differential-drive robot has to reach a target in a 2D map with fixed circular obstacles, using only eight range sensors. Two controllers are compared with the same robot model, sensors, speed limits, and test maps:

- **APF-SMC** (classical): an artificial potential field gives the desired heading, and a sliding mode controller tracks it.
- **PPO** (deep reinforcement learning): a neural network maps 11 inputs directly to the linear and angular velocity.

![Paths of both controllers in Tests 4, 8, and 6](results/figures/fig3_paths.png)

## Group 12

| Name | NIM |
| --- | --- |
| Ahmad Rafie Pradhana | 13223062 |
| Mubarok Syamil | 13223063 |
| Josh Adams | 13223069 |
| Afrizal Hendra Pratama | 13223080 |
| Aditya Al Farizi | 13223101 |

## Main results

| Test set | APF-SMC success | PPO success (mean ± SD of 3 seeds) |
| --- | --- | --- |
| 10 fixed layouts | 9/10 | 10/10 in every seed |
| 200 random maps | 89.5% | 99.3 ± 0.6% |
| 200 blocked maps | 69.5% | 93.2 ± 2.3% |

APF-SMC never collided. All of its failures are timeouts, and nearly all of them happen at local minima. PPO needs 21.7% less travel time on the nine layouts that both controllers solve, but it collided on 2.4% of the 400 new maps and often passes within 2 cm of an obstacle.

## Environment setup

Python 3.12 is recommended. No GPU is needed.

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The models were trained with Python 3.12.10, PyTorch 2.16.0 (CPU), Stable-Baselines3 2.9.2, and Gymnasium 1.4.0. These versions are also stored in `models/ppo_seed*/config.json`. Saving the demo as MP4 needs [ffmpeg](https://ffmpeg.org).

Run every command below from the root folder of the repository. To check the installation:

```bash
python -m pytest
```

## Code structure

```
navigation/                  simulator, controllers, and shared functions
├── config.py                robot, controller, and reward parameters, seeds, folders
├── kinematics.py            robot motion, goal errors, wheel speeds
├── sensing.py               range sensors, sensor noise, collision check
├── apf_smc.py               APF-SMC controller
├── environment.py           Gymnasium environment and PPO inputs and outputs
├── vector_env.py            vectorized environment used for training
├── maps.py                  10 fixed layouts and the random and blocked map generators
├── policy.py                loading of trained PPO models
├── simulation.py            single-episode and batch simulation
├── evaluation.py            tests on the fixed layouts
├── metrics.py               outcome counts and clearance
└── storage.py               CSV reading and writing
scripts/                     one file per experiment, listed below
tests/                       automated tests
models/ppo_seed1..3/         trained models with their training and test records
results/                     CSV results, plots, and the report figures
demo/                        demo videos
```

The scripts depend on `navigation`, and `navigation` does not depend on the scripts. `environment.py` and `vector_env.py` implement the same equations. `train_ppo.py` compares the two before training and stops if they differ by more than 1e-5.

Each folder in `models/` contains:

| File | Content |
| --- | --- |
| `best_model.zip` | model with the best validation result, used in all tests |
| `final_model.zip` | model after the last training step |
| `config.json` | training settings and package versions |
| `episodes.csv`, `log/progress.csv` | training episodes and PPO log |
| `validation.csv`, `training_curve.png` | validation results during training |
| `comparison_results.csv`, `comparison/` | both controllers on the 10 fixed layouts |
| `random_test_results.csv` | both controllers on the 400 new maps |

## Configuration

All parameters are in `navigation/config.py`: `RobotConfig` for the robot and simulation, `APFSMCConfig` for the classical controller, and `RewardConfig` for the PPO reward. PPO hyperparameters are at the top of `scripts/train_ppo.py`. Print the current values with:

```bash
python -m scripts.show_parameters
```

| Parameter | Value | Source |
| --- | --- | --- |
| Wheel radius | 0.030 m | measured |
| Track width, wheelbase | 0.135 m, 0.115 m | measured |
| Effective track width | 0.135 m | set equal to the track width, not calibrated |
| Robot radius | 0.10 m | estimated |
| Maximum speeds | 0.30 m/s, 3.0 rad/s | estimated |
| Sensors | 8 rays, 45° apart, 2.5 m range | simulation setting |
| Time step, time limit | 0.02 s, 40 s | simulation setting |
| Target tolerance | 0.02 m | simulation setting |

## Running the experiments

The trained models are included, so every step except training can be run directly.

| Command | Purpose | Output |
| --- | --- | --- |
| `python -m scripts.evaluate_apf_smc` | APF-SMC on the 10 fixed layouts | `results/apf_smc/` |
| `python -m scripts.compare_controllers` | both controllers on the 10 fixed layouts | `results/comparison/` |
| `python -m scripts.summarize_results` | comparison tables, McNemar test, forces in Test 4 | `results/test4_forces.csv` |
| `python -m scripts.evaluate_noise` | 400 maps with sensor noise of 0, 2, 5, and 10 cm | `results/noise_results.csv` |
| `python -m scripts.analyze_failures` | local minima and clearance on the 400 maps | `results/clearance_new_maps.csv` |
| `python -m scripts.analyze_map_geometry` | effect of map geometry and noise on failures | printed |
| `python -m scripts.plot_figures` | Figures 3 to 8 of the report | `results/figures/` |

`evaluate_noise` and `analyze_map_geometry` take a few minutes. The others finish in about a minute or less. Run `summarize_results` and `analyze_failures` before `plot_figures` if the files in `results/` have been removed.

### Training

```bash
python -m scripts.train_ppo --seed 1 --out models/new_seed1
```

Training takes about four minutes per seed on an Intel Core i5-12500H, plus a few minutes of testing. The script validates the model every 250,000 steps, keeps the best one, and then tests it on the 10 fixed layouts and the 400 new maps. It does not overwrite a folder that already contains results.

| Option | Default | Meaning |
| --- | --- | --- |
| `--seed` | 1 | random seed |
| `--timesteps` | 3000000 | number of training steps |
| `--blocked-share` | 0.5 | share of blocked maps during training |
| `--maps` | 200 | maps per type for validation and testing |
| `--out` | `models/ppo_seed<seed>` | output folder |

To test another model on the fixed layouts:

```bash
python -m scripts.compare_controllers --model models/new_seed1/best_model.zip --out results/new_seed1
```

### Demo

```bash
python -m scripts.demo
python -m scripts.demo --scene test4 --seed 2
python -m scripts.demo --save demo
```

The first command plays three scenes in a window; close the window to continue to the next scene. The available scenes are `test4`, `test6`, and `map329`. The last command writes MP4 files.

## Data

All maps are generated by the code, so no data set has to be downloaded.

| Set | Maps | Seed |
| --- | --- | --- |
| Training | generated during training, half random and half blocked | 1, 2, 3 |
| Validation | 200 random and 200 blocked, used only to choose `best_model.zip` | 999 |
| Test | 10 fixed layouts, 200 random, and 200 blocked | 2026 |

Random maps have five obstacles anywhere in the map. Blocked maps have one to three obstacles near the straight line from start to target.

## Reproducibility

- Retraining with the same seed on another computer can give a slightly different model because of floating-point differences.
- A few of the 400 maps are sensitive to the same differences. APF-SMC solved 318 maps on Windows and 316 on Linux.
- `noise_results.csv` and the files in `models/` come from Windows, and `clearance_new_maps.csv` comes from Linux.
- Computation times depend on the computer.
- In `config.json`, `hard`, `maps`, and `out` are the earlier names of the blocked-map share, the maps per type, and the output folder.

## Limitations

The simulation is kinematic. It has no motor dynamics, wheel slip, localization error, or moving obstacles, and the controllers have not been tested on the physical robot.

The use of generative AI tools in this project is declared in the report.
