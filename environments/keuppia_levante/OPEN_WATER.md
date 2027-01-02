# Free swimming in *Keuppia levante*

[Training](README.md#train-in-open-water) uses [`swim.load_swimmer()`](anatomical/swim.py). It reads the
anatomy from `anatomical/assets/keuppia_levante_anatomical.xml`, removes every world geom including the deck and adds a free joint to
the mantle before MuJoCo compiles the model. The animal can translate and rotate about all
three axes. All eight arms keep ten flexible segments each, with two hinges per segment.
The visual skin follows the moving body. To inspect the training model, call the loader.
Opening the original XML by itself shows the historical arm demonstration.

The animal got a new body on December 26, 2026, and no policy has been trained on it. The numbers
below belong to this body unless a sentence names the earlier one. The
[review](../../docs/reviews/KEUPPIA_PROPORTIONS_2026_12.md) lists both side by side.

## Hydrodynamics and trim

The mantle ellipsoid has the inertia of its volume at 1,025 kg/m³. With the masses of the 80 arm
segments the animal comes to 0.18617 kg. Each link has 99.95% gravity compensation at
its center of mass. That leaves about 0.91 mN of downward weight in water. This assumption
gives the controller a small sinking tendency to counter. There is no passive righting spring.

The 0.05% net weight (`NET_WEIGHT_FRACTION` in [`swim.py`](anatomical/swim.py)) is an unsourced enabling
assumption, not a density. The [literature survey](../../docs/investigations/swimmer_hold_2026_12/LITERATURE.md)
found no measured density for *Octopus* or *Eledone* (I1). Muscular coleoids that swim
continuously to stay up are 2–4% heavier than seawater (answer 3). The jet could not hover at
those weights. With the whole 15 mN budget pointing up, it supports at most
15 mN / (0.18617 kg × 9.81 m/s²) = 0.82% of the weight in air. The value equals
*Nanaimoteuthis*'s but is set separately. That swimmer's 0.05% was set to half of the 0.1% that the
fins of its earlier body could hold
([decision 44](../../docs/MARINE_TRAINING_PLAN_2026_12.md#47-hold-hold_trimv1-and-the-swimmers-weight-in-water)),
a limit that does not apply to the jet. Re-screen Hold whenever the value changes.

The mantle and all 80 arm segments interact with the [still seawater](../shared/motion/still_seawater.xml)
through MuJoCo's ellipsoid fluid model and the [added-mass solver](../shared/motion/hydrodynamics.py).
The model uses semi-implicit Euler with implicit hinge damping. Training uses 2 ms
physics steps and repeats evaluations at 1 ms. The independent scripted checks below
retain their 4 ms and 1 ms settings. The approximation omits self-contact, arm-to-arm fluid shielding,
the free surface and jet wake interactions.

## Controls

Every 10 ms the policy supplies four values in [−1, 1]. Each force acts in the animal's
frame. Its position and velocity then follow from the equations of motion.

| Input | Positive command | Negative command |
| --- | --- | --- |
| `jet_forward` | Forward along +X toward the straight arm | Mantle first |
| `jet_lateral` | Left along +Y | Right |
| `jet_vertical` | Up along +Z | Down |
| `arm_bend` | Pull tendon A | Pull B and C together |

A positive `jet_forward` moves the model with its arms ahead. Living octopuses jet with the mantle
ahead and the arms trailing. They can swim head first as well, which *Abdopus aculeatus* does at
about a quarter of the speed ([Huffard 2006](https://doi.org/10.1242/jeb.02435)).

For the first three inputs **u**, the resultant jet force is
`0.015 N × u / max(1, ‖u‖)`. The three components share a 15 mN budget. A full bend command
applies 0.16 N per active tendon. With all four commands zero, all actuator forces vanish.
The [saturation report](../shared/motion/SWIMMING.md#actuator-saturation) records force
commands in newtons, resultant thrust, the share of decisions at the shared
budget and the share of requests that needed rescaling.

The jet represents mean momentum transfer from a steerable funnel. Three body-fixed lines of
action approximate the force and moment as the funnel changes direction. Forward thrust acts
between the resting mass center and the line of the forward drag at 0.04 m/s, about 55% of the way
to the side and 30% of the way in height. Lateral force acts 48 mm ahead of the mass center to
generate yaw, at the height of the drag on a sideways motion. The vertical force acts through the
resting mass center to allow trim. These effective forces can generate a couple that a single
rigid nozzle could not. They are modeling choices, as are the force limits and the range of
directions. No fossil measurement establishes this propulsion system. The work report measures
positive mechanical work on the body and tendons. It excludes energy carried off by the jet, so
even a stationary animal using thrust can show near-zero body work.

## Reproduce the checks

Run `python -m pytest environments/shared/tests/test_keuppia_swim.py` from the repository root.
The tests exercise sinking, lift, trim, the tendon pull and steering in both directions. They
compare the half-second steering trajectories at 4 ms and 1 ms. The [shared training tasks](../shared/motion/SWIMMING.md)
use longer trials, randomized starts and a policy that must control depth and orientation
throughout the motion.

A constant command of `[0.645, 0, 0.061, 0]` from the level home pose at 4 ms moved the
whole-body center of mass 0.144 m forward in four seconds. The mean forward speed over
seconds 2–4 was 0.043 m/s. At ten seconds the same command had allowed 81 mm of depth loss
and 33° of tilt, both outside the training limits. Forward motion alone does not show that
the swimmer can hold depth or follow a direction.

### Sensitivity to lift and funnel position

Run `python -m environments.keuppia_levante.anatomical.validate_jet` on MuJoCo 3.10. At 2 cm/s forward
and down at 45°, the native vertical Kutta lift is 0.018 mN. Normalizing the lift direction
before applying the [engine's denominator floor](https://github.com/google-deepmind/mujoco/blob/3.10.0/src/engine/engine_passive.c)
gives 1.123 mN, 23% more than the model's submerged weight. A separate test with full diagonal
lateral and vertical thrust measures 0.357 mN·m of torque along the thrust vector. Moving
all three components to the forward site eliminates that torque.

With constant input `[0.45, 0, 0.06088, 0]` from home, changing one assumption at a time gives these
endpoints after eight seconds. The third value of the input carries the weight in water. Each cell
lists 4 ms then 1 ms.

| Model | Vertical change (mm, up positive) | Tilt (°) | First depth or tilt miss (s) |
| --- | ---: | ---: | ---: |
| Training model | −25.24 / −25.20 | 18.34 / 18.32 | 7.1 / 7.1 |
| Normalized lift | −10.34 / −10.33 | 6.18 / 6.18 | None |
| Single nozzle | +21.99 / +21.96 | 7.61 / 7.61 | None |

The comparison excludes horizontal drift because the command requests travel. The
agreement across timesteps shows how strongly the model choices affect trim. It cannot
establish which choice matches the animal. Both alternatives stay outside training.

### The scripted push of the shared sweep

`python -m environments.shared.motion.swim_sensitivity` pushes with the forward jet and swings the arm for five
seconds, to compare [weights and drag coefficients](../shared/motion/SWIMMING.md#buoyancy-and-drag-sensitivity).
At the weight and drag of the training model the animal ends 204.6 mm from its start, measured
horizontally, and crosses the 0.2 m drift limit after 4.91 s. The earlier body ended 181.6 mm away
and stayed inside. The sequence steers nothing and is no trial of station keeping, so the limit was
left as it is.
