# Quetzalcoatlus northropi in a glide

*Anatomical and motion review, 2027-01-01 · MuJoCo 3.10.0*

The reconstructed animal travels 95.15 m forward in four seconds and loses 6.39 m of height.
Two choices have a particularly strong effect on that result. Increasing the effective wing area to
match the drawn membranes reduces the drop to 4.19 m. Moving the torso's centre of mass just 1 cm
toward the bill increases the drop to 19.81 m. We can reproduce the flight of this model. The fossil
evidence cannot fix either quantity accurately enough to infer the flight performance of the animal.

![Dorsal view at rest with the fourth finger, wrist, elbow and trailing edge marked on one side and the force panel outlined on the other. An inset shows the reconstructed head.](quetzalcoatlus_anatomy.webp)

The inset has its own scale. The dot on the right marks where the code applies the combined air force
on one wing. Both wings receive the same treatment. The [interactive view](https://mesozoiclabs.com/docs/models/quetzalcoatlus_northropi/anatomical#where-lift-and-drag-act)
also shows how that force can be divided among narrower strips.

## Evidence for the reconstruction

The type specimen, TMM 41450-3 from the Javelina Formation in Big Bend, Texas, preserves only part of a
left wing. [Andres & Langston (2021)](https://doi.org/10.1080/02724634.2021.1907587) distinguish the
giant *Q. northropi* from *Q. lawsoni*. The smaller species helps us reconstruct the genus. Its head
and trunk cannot supply direct measurements for the giant.

| Feature | Evidence | Interpretation in this model |
| --- | --- | --- |
| Upper arm | [Witton & Habib (2010)](https://doi.org/10.1371/journal.pone.0013982) report a 544 mm left humerus. | Shoulder and elbow landmarks are 540 mm apart. Joint spacing approximates the reported bone length. |
| Hand | The same authors estimate that the wing finger accounts for 47% of wing length. | Apply the fraction to the projected 4.80 m shoulder-to-tip reach. The finger starts 2.744 m from the midline and extends another 2.256 m along the span. The wrist bend and sweep are choices. |
| Full span | Giant azhdarchid estimates of 10–11 m in Witton & Habib. | The tips rest 10.00 m apart, with 0.40 m between the shoulders. |
| Mass | [Table 2](https://doi.org/10.1371/journal.pone.0013982.t002) examines multiple masses for the giant. | We use 200 kg at full scale and repeat the trial at 180, 225 and 250 kg. The 80% central mass fraction is assumed. |
| Head and legs | The type wing provides no direct constraints on the face, neck posture or hindquarters. | The long bill reaches 3.95 m ahead of the shoulders. The trailing toes reach 2.253 m behind them. The crest profile, markings and soft tissues are speculative. |
| Membranes | The fossil leaves the trailing edge and attachment to the leg uncertain. | The swept outline covers 8.023 m² in plan view between the shoulders and tips. The straight aerodynamic panels cover 7.20 m². |

The [landmarks and sources](https://github.com/mesozoic-labs/mesozoic-skins/blob/main/quetzalcoatlus_northropi/sculpt/adult.json)
use the midpoint between the shoulders as their origin. The [sculpt guide](https://github.com/mesozoic-labs/mesozoic-skins/tree/main/quetzalcoatlus_northropi/sculpt)
describes how the outlines, pigment, relief and weights are made. The membrane area comes from integrating
the difference between the leading and trailing edges from 0.20 to 5.00 m on each side. It excludes
the inner overlap. Curved surface area would be a different quantity.

## From anatomy to forces

In the [model](../../environments/quetzalcoatlus_northropi/anatomical/assets/quetzalcoatlus_northropi_anatomical.xml), +X points forward, +Y left and +Z up.
The torso moves freely in space. The head, neck, trunk and hind limbs share one rigid body, as do the
arm, wrist and fingers of each wing. The only moving joints within the animal are the four shoulder hinges.

| Rigid body | Mass | Centre of mass relative to body origin, m | Principal inertias, kg m² |
| --- | ---: | --- | --- |
| Torso | 160 kg | (0, 0, 0) | (10, 155, 160) |
| Left wing | 20 kg | (0, 1.40, 0) | (24, 1.2, 25) |
| Right wing | 20 kg | (0, −1.40, 0) | (24, 1.2, 25) |

These inertias and the positions of the masses are design assumptions. In the neutral pose the three
mass centres and both force sites share the same X coordinate. That alignment gives the vertical force
very little leverage to pitch the body. There is no explicit aerodynamic pitching moment, damping from
body drag, tail surface or independent neck control to restore balance after a change in trim.

Each wing tapers linearly from a 1.40 m root chord to 0.10 m at the tip. Its area is
`4.8 × (1.40 + 0.10) / 2 = 3.60 m²`. For this trapezoid the spanwise centroid lies
`4.8 × (1.40 + 2 × 0.10) / (3 × (1.40 + 0.10)) = 1.707 m` outboard of the shoulder.
The matching quarter-chord site is 1.907 m from the centre line. Weight divided by the two areas is
272.5 N/m². The aspect ratio using the full span is 13.89.

The [air calculation](../../environments/shared/motion/README.md#add-another-glider) uses the velocity at each
moving site relative to air. It resolves that velocity along the chord and normal to the panel and
uses `½ ρ V² S` to scale the local lift and drag coefficients. The lift slope near zero is 5 per radian.
The normal coefficient is bounded at ±1.2. Profile drag is 0.04 and induced drag adds `0.03 × CL²`.
The broadside continuation keeps the loads finite outside the intended range. It cannot predict stall.
The XML alone has gravity and motors. Run the Python stepper to apply air loads.

## What the motors had to do

The [reference run](../../environments/quetzalcoatlus_northropi/anatomical/assets/validation.json) starts with neutral joints
at 100 m and 24 m/s horizontally. The first command asks each leading edge to rise by 0.08 rad. Both
elevation targets remain at zero. Angular deflection, local airflow and angle of attack then change
throughout the trial. Gravity is 9.81 m/s². Still air has density 1.225 kg/m³.

| Hinge per side | Range | Position gain, N m/rad | Velocity gain, N m s/rad | Torque limit | Peak absolute torque |
| --- | ---: | ---: | ---: | ---: | ---: |
| Elevation | ±0.35 rad | 45,000 | 1,700 | 4,500 N m | 1,413.55 N m |
| Wing pitch | ±0.30 rad | 1,200 | 65 | 120 N m | 96.00 N m |

The [audit](../../environments/quetzalcoatlus_northropi/anatomical/assets/audit.json) samples loads every 2 ms.
At the first step the pitch error gives `1,200 × 0.08 = 96 N m`, 80% of the limit. Peak travel across
the four hinges is 26.87% of the distance from neutral to a stop. The vertical component of the total
wing force peaks at 1,980 N and averages 1,879 N against 1,962 N of weight. Those limits describe the
servos in this experiment. Fossils cannot establish that the shoulder muscles could supply those moments.

## Flight checks and sensitivity

| Change from the reference, one at a time | Forward travel | Height lost |
| --- | ---: | ---: |
| None | 95.15 m | 6.39 m |
| Neutral pitch targets | 99.65 m | 16.30 m |
| No air | 96.00 m | 78.52 m |
| Mass of 180 kg | 93.78 m | 4.37 m |
| Mass of 225 kg | 96.63 m | 8.88 m |
| Mass of 250 kg | 97.89 m | 11.30 m |
| Effective area of 8.02 m² | 93.69 m | 4.19 m |
| Effective area of 9.55 m² | 91.08 m | 0.70 m |
| Effective area of 11.36 m² | 88.15 m | −2.67 m |
| Torso mass centre 1 cm aft | 88.93 m | −3.51 m |
| Torso mass centre 1 cm forward | 97.70 m | 19.81 m |
| Four strips per wing | 95.146 m | 6.382 m |
| Eight strips per wing | 95.146 m | 6.381 m |

- **Mass and balance.** Mass trials scale the inertias and all three masses proportionally. In the last
  two balance trials only the torso's inertial centre moves. The whole animal's centre shifts by 8 mm.
  Both shifts take the glide outside the reference descent limits. A pitching-moment model and evidence
  for fore-aft balance are priorities before testing longer glides.
- **Area.** The area trials multiply the forces at unchanged sites. The two largest areas come from
  [table 1 of Witton & Habib](https://doi.org/10.1371/journal.pone.0013982.t001), from reconstructions
  with different masses and spans. Those trials isolate area alone. A negative drop records a transient
  gain in height. The initial speed provides kinetic energy and the servos can do work. These four seconds
  cannot establish sustained climbing or an equilibrium glide ratio.
- **Discretisation.** The strips each have their own area, centroid and local airspeed. They preserve
  the total area and first moment. The change from four to eight strips is under 1 mm of drop in this
  symmetric test. Halving the physics step changes the single-panel result by about 2 mm. In vacuum
  the 2 ms step gives 78.519 m of drop, 3.9 cm beyond the analytic 78.48 m.
- **Scope.** There is no thrust, flapping, launch, landing, body drag, spanwise force, wake interaction
  or flexible membrane. The shallow-glide coefficients have no experimental calibration for this species.

## Bank recovery and heading

The [feedback script](../../environments/quetzalcoatlus_northropi/anatomical/audit.py) uses the same 18 observations
and two pitch adjustments as the [Gymnasium task](../../environments/quetzalcoatlus_northropi/anatomical/env.py).
Every 50 ms it forms `c = clip(8 × bank + 1.5 × roll_rate − 2 × lateral_speed, −1, 1)`, using radians,
rad/s and m/s. It sends `[−c, c]`. The gains were selected on the +5° start. The corresponding negative
starts check reflection symmetry. They do not constitute independent training seeds.

| Initial condition and controls | Peak lateral drift | Peak absolute bank in last second | Final heading | Height lost |
| --- | ---: | ---: | ---: | ---: |
| Level, fixed or feedback | 0.00 m | 0.00° | 0.00° | 6.39 m |
| +2.5°, fixed | 2.53 m | 0.90° | +0.13° | 6.45 m |
| +2.5°, feedback | 0.10 m | 0.15° | −11.66° | 6.53 m |
| +5°, fixed | 5.05 m | 1.81° | +0.25° | 6.62 m |
| +5°, feedback | 0.22 m | 0.13° | −23.22° | 6.95 m |
| Roll pulse, fixed | 0.257 m | 0.87° | +1.62° | 6.39 m |
| Roll pulse, feedback | 0.005 m | 0.01° | +0.54° | 6.39 m |

The pulse is a 250 N m torque about world +X applied to the torso from 1.0 to 1.1 s. All starts
completed four seconds. All five unforced feedback trials stayed within 0.5 m laterally, lost between
0 and 10 m and kept bank under 1° in the last second. These checks measure the simulated task only.

**A small lateral error can hide a large heading error.** From +5° the feedback controller cuts peak
drift by 96% and spends an extra 0.32 m of height doing it. The torso finishes pointing 23.22° to the
right of the intended course. The controller ignores yaw, and the force law omits spanwise drag.
A controller for directional flight would need a heading test and a model of sideslip.

### Local training comparison

One [CPU pilot](quetzalcoatlus_ppo.json) used seed 0, 32,000 decisions, Stable-Baselines3 2.9.0, PyTorch 2.13.0 and MuJoCo 3.10.0.
The [training script](../../environments/quetzalcoatlus_northropi/anatomical/train.py) normalises observations, saves the
statistics and reloads the checkpoint for deterministic evaluation. The policy finished all five starts
and the pulse. Peak drift at −5° and +5° was 3.77 m and 4.49 m respectively. At +5° it lost 7.16 m
and finished at −1.20° heading. A single seed offers a baseline for further trials. Neither the
[reference replay](../../environments/quetzalcoatlus_northropi/anatomical/glide.gif) nor the bank comparison uses PPO.

## Reproduce the review

From a source checkout, run the following commands. The first two need only the base installation.
The tests use the `test` extra. The still needs the `viz` extra and an OpenGL context. On headless Linux
prefix the render command with `MUJOCO_GL=egl`. The optional training run needs the `train` extra.

```bash
python -m environments.quetzalcoatlus_northropi.anatomical.validate
python -m environments.quetzalcoatlus_northropi.anatomical.audit --trace flight.npz
python -m pytest environments/shared/tests/test_quetzalcoatlus_reference.py environments/shared/tests/test_aerodynamics.py
python -m environments.quetzalcoatlus_northropi.anatomical.render --plate docs/reviews/quetzalcoatlus_anatomy.webp
python -m environments.quetzalcoatlus_northropi.anatomical.train glide-pilot --seed 0 --steps 32000
```

The [training tests](../../environments/shared/tests/test_quetzalcoatlus_reference.py) also check the
10 m span, bill and toe bounds, textured materials, shoulder motion and identical descents with the
skins removed. The two skin exports were each checked against 49 hinge-sweep frames, all 16 combinations
of joint limits and 97 recorded poses. The [skin checks](https://github.com/mesozoic-labs/mesozoic-skins/blob/main/quetzalcoatlus_northropi/sculpt/check.py)
measure stretching near the shoulder blend. Passing them does not rule out every surface intersection.
