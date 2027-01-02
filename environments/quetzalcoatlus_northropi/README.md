# Quetzalcoatlus northropi

How much altitude does a glider lose over four seconds? Start the model level, 100 m up and travelling
at 24 m/s. Its shoulders hold the wings out and pitch both leading edges up by a target of 0.08 radians
(4.6°). Gravity and the air forces determine the path. There is no thrust or prescribed root motion.

![The camera follows the model as it glides 95.15 m forward and descends from 100 m to 93.61 m.](anatomical/glide.gif)

## Model

| | Anatomical |
| --- | --- |
| Species and embodiment | `quetzalcoatlus_northropi` / `anatomical` |
| Model and surfaces | [MuJoCo XML](anatomical/assets/quetzalcoatlus_northropi_anatomical.xml) and [six textured skins](anatomical/assets/skins/) |
| Air and commands | [Wing parameters and initial state](anatomical/glide.py) and [shared air forces](../shared/motion/aerodynamics.py) |
| Environment | [`GlideEnv`](anatomical/env.py), available through Gymnasium |
| Motion checks | [Level glide](anatomical/assets/validation.json) and [loads, bank recovery and sensitivity](anatomical/assets/audit.json) |
| Training | [Four aerial behaviors](#train-the-aerial-behaviors) · [PPO settings](../../configs/quetzalcoatlus_northropi/anatomical/glide.toml) · [Train and score a policy](#train-and-score-a-policy) |
| Explore | [Animal profile](https://mesozoiclabs.com/animals/quetzalcoatlus_northropi) · [Model page](https://mesozoiclabs.com/docs/models/quetzalcoatlus_northropi/anatomical) · [3D Playground](https://mesozoiclabs.com/play/quetzalcoatlus/) |

### Anatomical review

The 10 m wings rest on a short upper arm, a long forearm and hand, and a fourth finger that reaches
nearly halfway across each outstretched wing. The 540 mm shoulder-to-elbow distance approximates a
544 mm humerus reported from the type specimen, TMM 41450-3. Only part of a wing survives from that
individual. The long bill, crest and trailing legs are reconstructions. See the
[annotated view](../../docs/reviews/quetzalcoatlus_anatomy.webp) and
[anatomy and motion review](../../docs/reviews/QUETZALCOATLUS_GLIDE.md) for measurements and sources.

The full-scale model weighs 200 kg. The head, neck and legs move with the torso. Each wing has two
shoulder hinges. The elbow, wrist and fingers keep their shape. The skin moves with the three bodies
without adding mass, lift or contact. Air forces act on two tapered panels covering 7.20 m². The
visible wings have a curved outline covering about 8.02 m² between shoulders and tips.

**Scope.** The simulation starts in flight. It omits thrust, flapping, launch, landing, body drag,
wake interactions and membrane flex. The result depends strongly on the assumed masses, balance
and coefficients. It cannot establish how the living pterosaur flew.

## Run the comparison

From a [source checkout](../../README.md#getting-started) with the base dependencies installed, run

```sh
python -m environments.quetzalcoatlus_northropi.anatomical.validate
```

The three runs share an initial pose, velocity and gravity of 9.81 m/s². The first two use still air
at 1.225 kg/m³. The third keeps the first run's shoulder targets and removes the air. We measure the
centre of mass of the entire animal, including both moving wings.

| Run | Pitch target per side | Forward travel | Height lost |
| --- | ---: | ---: | ---: |
| Glide | 0.08 rad | 95.15 m | 6.39 m |
| Neutral | 0 rad | 99.65 m | 16.30 m |
| Vacuum | 0.08 rad | 96.00 m | 78.52 m |

The neutral model goes farther forward but drops an extra 9.91 m. Even with level wing targets, the
falling wing meets the air at a positive angle and develops lift. Free fall over four seconds would
lose 78.48 m analytically. The 2 ms semi-implicit steps account for the additional 3.9 cm.

The [validator](anatomical/validate.py) exits nonzero on failure. The glide must advance over 90 m, lose between
0 and 10 m and save over 5 m against neutral. All runs must stay within 1 cm of the centre line at
20 Hz. In vacuum the drop must agree with free fall within 5 cm, and forward travel within 1 cm.
The [tests](../../environments/shared/tests/test_quetzalcoatlus_reference.py) also repeat the trial
at 1 ms. The glide lost 6.390 m there, a change of about 2 mm.

To update the [quarter-second samples](anatomical/assets/validation.json), run
`python -m environments.quetzalcoatlus_northropi.anatomical.validate --json environments/quetzalcoatlus_northropi/anatomical/assets/validation.json`.
The [website guide](https://mesozoiclabs.com/docs/flight-models) charts a copy of this file.

## Recover from a bank

```sh
python -m environments.quetzalcoatlus_northropi.anatomical.audit --trace flight.npz
```

The [audit](anatomical/audit.py) compares fixed shoulder targets with a feedback controller from five initial
banks, then applies a short roll torque to each controller from a level start. The controller uses
only bank angle, roll rate and lateral speed. It raises the pitch of one wing and lowers the other.
The model can stay close to the intended line while pointing in a different direction.

| Starting bank +5° | Fixed targets | Feedback |
| --- | ---: | ---: |
| Largest lateral drift | 5.05 m | 0.22 m |
| Peak bank magnitude during last second | 1.81° | 0.13° |
| Final heading | +0.25° | −23.22° |
| Height lost | 6.62 m | 6.95 m |

The controller improves roll recovery and leaves heading uncontrolled. The wing calculation omits
spanwise drag. The [full review](../../docs/reviews/QUETZALCOATLUS_GLIDE.md#bank-recovery-and-heading)
includes the other starts, disturbance test and training comparison.

Use `--json environments/quetzalcoatlus_northropi/anatomical/assets/audit.json` to refresh the report. The optional
`--trace` writes the **level reference** for rendering and Blender. It holds time in seconds and 97
MuJoCo `qpos` rows at 24 Hz including both endpoints. Only the recorded images and poses are
interpolated. The air calculation always steps at 500 Hz in the reference run.

## Train the aerial behaviors

In the [main Colab notebook](https://colab.research.google.com/github/mesozoic-labs/mesozoic-labs/blob/main/notebooks/sb3_training.ipynb)
choose `quetzalcoatlus_northropi`, `anatomical`, PPO and one of `hold`, `recover`, `locomote`
or `follow_direction`. Use the same settings in [Train a model](../../.github/workflows/train.yml).
Keep `glide` to repeat the original single-task pilot. Its default is 32,000 decisions.

For a side-by-side comparison, open [the aerial notebook](../../notebooks/aerial_training.ipynb) in local Jupyter or
[open it in Colab](https://colab.research.google.com/github/mesozoic-labs/mesozoic-labs/blob/main/notebooks/aerial_training.ipynb).
**Run all** trains Hold for 800 decisions with seed 0 and compares the saved policy with fixed
4.6° wing targets. Each trial starts in midair and lasts up to four seconds.

| Task | What the policy practises | Evaluation flights |
| --- | --- | --- |
| Hold | Settle into a steady descent at 24 m/s with wings level | Level start and ±1° banks |
| Recover | Regain that glide after a roll upset | ±2.5° and ±5° banks, then two separate flights with opposite roll torques |
| Locomote | Match a requested airspeed while limiting energy lost per metre | 23.5, 24 and 24.5 m/s |
| Follow Direction | Steer the path of travel while limiting sideslip | Each speed with a course 2° left or right |

To train locally from the repository root, run the following commands. Each training command writes a new directory. Omit `--warm-start` to train any task independently.

```sh
python -m pip install -c constraints.txt -e ".[train]"
runs=logs/quetzalcoatlus_northropi/anatomical/ppo_screen
python -m environments.shared.motion.train_aerial quetzalcoatlus_northropi \
  --behavior hold --steps 800 --seed 0 --output $runs/hold
python -m environments.shared.motion.train_aerial quetzalcoatlus_northropi \
  --behavior recover --warm-start $runs/hold --output $runs/recover
python -m environments.shared.motion.train_aerial quetzalcoatlus_northropi \
  --behavior locomote --warm-start $runs/recover --output $runs/locomote
python -m environments.shared.motion.train_aerial quetzalcoatlus_northropi \
  --behavior follow_direction --warm-start $runs/locomote --output $runs/follow
python -m environments.shared.motion.train_aerial --evaluate $runs/follow
```

The [PPO trainer](../shared/motion/train_aerial.py) defaults to one 800-decision rollout on CPU and seed 0.
Use a positive multiple of 800 for a longer run. A warm start transfers the previous task's policy
weights and observation statistics for this species, then starts a new optimizer and step budget.
The original [18-observation pilot](#try-the-controls) uses a different input format.

Keep `run.json`, `policy.zip` and `observation.pkl` together. Only load trusted runs.
Pickle can execute code. The trainer checks file hashes and the model, task and scoring code before
loading, including the [shared behavior order](../shared/behaviors.py). Use the same training
revision for a whole sequence. Start fresh if a checkpoint predates this check.
Evaluation freezes the statistics and uses deterministic actions. Training writes both
controllers' results to `evaluation.json`. Using `--evaluate` alone prints a fresh report without
changing the files.

### Choose where to train

| Route | Start a run | Retrieve it |
| --- | --- | --- |
| [Colab notebook](../../notebooks/aerial_training.ipynb) | Set `BEHAVIOR` and `STEPS`. Use `PARENT_DIR` for the previous run if desired. | Select `USE_GOOGLE_DRIVE` before training or download the ZIP before disconnecting. |
| [Google Colab CLI](../../deploy/colab/README.md#train-a-glider) | Preview the committed notebook on CPU. Only `--submit` requests a runtime. | The CLI saves to [Drive](../../docs/DRIVE_LAYOUT.md#aerial-runs) and records a receipt before disconnecting. |
| [GitHub Actions](../../.github/workflows/train-aerial.yml) | Select **Train aerial PPO → Run workflow**. Choose the behavior, steps per task and seed. | Download the `aerial-<run-id>-<attempt>` artifact from the workflow run within 14 days. |
| [Google Cloud Batch](../../deploy/batch/README.md#run-a-glider) | Preview one behavior and seed in a pinned training image. | Download the verified files from the run's Cloud Storage folder. |

To check a Colab campaign from the terminal without allocating a runtime, run

```sh
python -m deploy.colab.launch --campaign glide --species quetzalcoatlus_northropi \
  --behavior hold --seeds 0 --total-timesteps 800 --hardware CPU
```

**Train aerial PPO** defaults to a single Hold pilot. Enable `curriculum` to train each task
through the selected behavior, starting from Hold. For example, the following GitHub CLI
command **starts** a four-stage job on a hosted CPU runner with a 60-minute limit.

```sh
gh workflow run train-aerial.yml -f behavior=follow_direction -f steps=800 -f seed=0 -f curriculum=true
```

The artifact includes a comparison table and one folder per task. Extract it into `aerial/`
at the commit in `summary.md` and run
`python -m environments.shared.motion.train_aerial --evaluate aerial/follow_direction`.
A workflow run in this public repository makes the results available to readers. The workflow
only transfers weights produced in the same job.

### Reading the first results

A trial **completes** if the model flies for four seconds. It **settles** if it also stays within
the [tracking limits](../shared/motion/README.md#score-a-glide) for at least the final half-second.
In one local run of the commands above both controllers completed all 18 flights.

| Task | PPO settled | Fixed targets settled |
| --- | ---: | ---: |
| Hold | 1/3 | 1/3 |
| Recover | 1/6 | 2/6 |
| Locomote | 0/3 | 0/3 |
| Follow Direction | 0/6 | 0/6 |

In Follow Direction, the policy reduced mean absolute course error from 2.00° to 1.60° while
peak sideslip rose from nearly zero to 7.57°. This single seed and short budget check the training
workflow. Reliable speed and turn control remain open questions. The tasks have no registered
Gymnasium ID or certification. The site replays still show the original reference controllers.

## Try the controls

[GlideEnv](anatomical/env.py) is the Gymnasium task for controlling a shallow glide. Its ID is
`MesozoicLabs/QuetzalcoatlusNorthropi-Anatomical-v0`. To repeat the scripted glide, run

```python
import gymnasium as gym
import environments

with gym.make("MesozoicLabs/QuetzalcoatlusNorthropi-Anatomical-v0") as env:
    observation, info = env.reset(seed=0, options={"bank_deg": 0})
    for _ in range(80):
        observation, reward, terminated, truncated, info = env.step([0.0, 0.0])
        if terminated or truncated:
            print(info)
            break
```

- By default reset samples an initial bank uniformly from −5° to +5° with the environment seed.
  Use `bank_deg` to pin it within that range. Positive bank raises the left wing.
- The two actions adjust left and right pitch independently every 50 ms. An action of −1 sets
  the target to 0 rad, 0 keeps 0.08 rad, and +1 sets 0.16 rad. Both elevation targets stay at zero.
- The 18 observations are MuJoCo's torso quaternion, four hinge angles, root linear and angular
  velocities, and four hinge rates. Hinge order is left elevation, left pitch, right elevation,
  right pitch. The info dictionary reports forward, lateral and vertical positions in metres.
- The provisional reward tracks centre-of-mass velocity (24, 0, −1.7) m/s. It is
  `exp(−cost)`, with cost equal to squared velocity error divided by 4, plus 10 times
  (1 − cosine of torso tilt) and 0.05 times the sum of squared actions.
- A tilt over 45°, forward speed below 15 m/s or reaching zero altitude ends the episode with
  zero reward. The four-second time limit truncates it. These limits keep the task near a
  forward glide. They are modelling choices.

Switch the reset to `bank_deg=5` and pass `level_wings(observation)` from
`environments.quetzalcoatlus_northropi.anatomical.audit` into `env.step` to repeat the feedback test.

### Train and score a policy

Choose `quetzalcoatlus_northropi`, `anatomical` and `glide` in the [SB3 notebook](../../notebooks/sb3_training.ipynb)
or [GitHub Actions](../../.github/workflows/train.yml). To train locally, run

```sh
python -m pip install -c constraints.txt -e ".[train]"
python -m environments.shared.train --species quetzalcoatlus_northropi --embodiment anatomical run --mode train --behavior glide --total-timesteps 32000
```

The trainer saves a new run in `logs/quetzalcoatlus_northropi/anatomical/ppo_screen/<run_id>/`.
To repeat scoring, supply that path to
`python -m environments.quetzalcoatlus_northropi.anatomical.train --evaluate <run_directory>`.

[Training](anatomical/train.py) collects 800 decisions per rollout and uses two hidden layers of 32 units. The run
directory holds `run.json`, `policy.zip`, `observation.pkl` and `evaluation.json`. Keep the policy and
its observation statistics together. Load only your own trusted runs because the files use pickle.
Evaluation freezes the statistics and scores deterministic actions on the same five starts and pulse
as the reference controllers. Watch final heading, speed, drift and drop alongside the return.

One [32,000-decision pilot](../../docs/reviews/quetzalcoatlus_ppo.json) completed the six tests. At +5° its largest drift was 4.49 m, against
0.22 m for the feedback script. Neither replay uses a learned policy.

## Geometry and assumptions

- **Body.** The [MJCF](anatomical/assets/quetzalcoatlus_northropi_anatomical.xml) uses a 160 kg rigid torso including the head, neck and legs, with
  two 20 kg rigid wings. Mass distribution, inertias, actuator strengths, posture and soft-tissue
  outline are provisional. +X points forward, +Y left and +Z up. Each shoulder has a mirrored
  elevation hinge and a pitch hinge. Positive pitch raises the leading edge on both sides.
- **Wings.** Each shoulder lies 0.20 m from the midline. Each panel spans 4.8 m with a chord
  tapering linearly from 1.40 m to 0.10 m. The two panels give 7.2 m² and a wing loading of
  272.5 N/m². The wing area, the location of the centre of mass on the quarter-chord line and
  the aerodynamic coefficients are assumptions. Changing the balance could change the result substantially.
- **Forces.** Each wing has a pressure site on its quarter-chord line at the spanwise area
  centroid, 1.707 m from the shoulder. The [shared air model](../shared/motion/README.md#add-another-glider)
  uses the site's velocity, including shoulder and body rotation. The XML alone has no air response.
  [This trial](anatomical/glide.py) sets a lift slope of 5 per radian near zero, a normal coefficient limit of
  1.2, profile drag of 0.04 and induced drag factor of 0.03. The shoulder target and the angle of
  attack differ as the animal moves.

Changing the mass from 200 to 250 kg raises the four-second drop from 6.39 to 11.30 m. Moving the
torso centre of mass forward only 1 cm raises it to 19.81 m. The [sensitivity tests](anatomical/audit.py) also
vary effective wing area and divide the wings into four and eight strips with separate local airspeeds.

## Replay and skin

```sh
python -m pip install -c constraints.txt -e ".[viz]"
python -m environments.quetzalcoatlus_northropi.anatomical.render --output glide.gif --still glide.webp
python -m environments.quetzalcoatlus_northropi.anatomical.render --plate anatomy.webp
```

On headless Linux set `MUJOCO_GL=egl` before rendering. The GIF tracks the simulated centre of mass.
The still captures 1.5 s. The XML loads the detailed skin by default. To see the underlying panels in
MuJoCo, disable skin group 1 and enable geom group 3. The XML needs the `skins/` directory beside it.
Stepping the XML on its own omits the Python air forces.

The [Blender build guide](https://github.com/mesozoic-labs/mesozoic-skins/tree/main/quetzalcoatlus_northropi/sculpt)
explains the editable sculpt, joint sweep and recorded glide. To inspect a larger texture export,
add `--skin ../mesozoic-skins/build/quetzalcoatlus_northropi/demo_skin` to the render command.

With a neighbouring website checkout and FFmpeg with libx264, regenerate the glide and bank videos,
their posters, the anatomy close-ups and both turntables with

```sh
python -m environments.quetzalcoatlus_northropi.anatomical.render --site ../website
python -m tools.render_turntables quetzalcoatlus_northropi-anatomical --site ../website
```

The [Playground build](https://github.com/mesozoic-labs/website/tree/main/apps/playground) uses the
same level trace for its repeating wing motion. The scenery and repeated travel are for display.
For tests, install the `test` extra and run

```sh
python -m pytest environments/shared/tests/test_quetzalcoatlus_reference.py environments/shared/tests/test_aerodynamics.py
```
