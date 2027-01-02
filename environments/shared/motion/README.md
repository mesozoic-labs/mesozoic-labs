# Shared physics and measurements

Use the [walking courses](#reusing-the-walking-courses) for terrain and foot-contact measurements.
For a flying animal, start with the [wing loads and glide reference](#add-another-glider).
For a free swimmer, start with the [submerged physics and trajectory measurements](#add-another-fully-submerged-animal).
The [aquatic modeling guide](https://mesozoiclabs.com/docs/aquatic-models) also covers dry trials of marine animal mechanisms.

## Reusing the walking courses

The shared helpers build MuJoCo terrain, issue timed curvature commands and measure foot contact and body motion. Each species supplies its MJCF, foot collision geoms, controller, and acceptance criteria. The working examples below run from a source checkout with MuJoCo and NumPy installed.

## Run a species on uneven ground

This example runs the Stegosaurus controller over a 3.5 cm mound and counts complete swings of the left forefoot. `surface_loads[1]` measures whether a foot actually loaded the mound. The entries in `loads` and `clearance` follow the insertion order of the foot mapping. [Stegosaurus integration test](../tests/test_locomotion_courses.py)

```python
import mujoco
import numpy as np

from environments.shared.motion.footfalls import swing_events
from environments.shared.motion.ground_contacts import GroundContacts
from environments.shared.motion.locomotion_courses import Course, Mound
from environments.stegosaurus_stenops.anatomical.build import MODEL_PATH
from environments.stegosaurus_stenops.anatomical.walk import WalkController

course = Course(mounds=(Mound(x=1.42, y=0.25, x_radius=0.35, y_radius=0.25, height=0.035),))
model = course.model(MODEL_PATH)
data = mujoco.MjData(model)
course.reset(model, data)
controller = WalkController(model)
pads = {}
for leg in ("lf", "rf", "lh", "rh"):
    foot = model.body(f"{leg}_foot").id
    ids = np.flatnonzero((model.geom_bodyid == foot) & (model.geom_contype != 0))
    pads[leg] = [model.geom(i).name for i in ids]
probe = GroundContacts(model, pads, course.surface_names())

body_weight = mujoco.mj_getTotalmass(model) * abs(model.opt.gravity[2])
loaded, gaps, mound_load = [], [], []
for step in range(round(7.0 / model.opt.timestep)):
    controller.step(data)
    mujoco.mj_step(model, data)
    if step % 10 == 0:
        mujoco.mj_forward(model, data)
        sample = probe.measure(model, data)
        loaded.append(sample.loads[0] > 0.01 * body_weight)
        gaps.append(sample.clearance[0])
        mound_load.append(sample.surface_loads[1])
landings, peak_gaps, shallow_reloads = swing_events(loaded, gaps, minimum_clearance=0.005)
print(len(landings), "complete left forefoot swings. Peak mound load (N)", max(mound_load))
```

For a slope, use `Course(pitch_deg=5)` to rise towards +X or `Course(bank_deg=3)` to rise towards +Y. Negative values reverse the gradient. Mounds are elliptical caps on a level base. Their positions, radii and peak heights are in metres. `course.height(x, y)` gives the exposed surface height for a controller that uses terrain information. The MJCF needs a fixed plane centered on the world origin and a free root joint. Models with different names can pass `floor_name` to both `course.model` and `course.surface_names`, and `root_joint` to `course.reset`. Reset aligns the neutral body with the initial plane once. [Terrain implementation](locomotion_courses.py)

For another species, map each foot to **all of its ground-contacting geom names**. The probe sums normal forces per foot and per terrain geom in newtons. It also returns the contact positions projected onto horizontal XY, force on other body parts, signed local clearance, and load-weighted slip along the contact surface in m/s. Clearance queries use MuJoCo's geometry-distance support and saturate at `distance_limit` (default 0.5 m). `swing_events` counts an unloading and reloading cycle only when its peak gap exceeds the chosen clearance. Partial swings at either edge of the sample window are excluded. Shallow reloads have their own count. [Ground measurements](ground_contacts.py) · [Footfall measurements](footfalls.py)

## Record a turn

`TurnCourse(radius_m, entry_s, turn_s, exit_s)` defines straight entry, a constant-curvature arc and straight exit. Radius is positive for a left turn and negative for a right turn. At each control update pass `course.curvature_at(t)` to the species controller, where `t` is elapsed simulation time. Record actual trunk XY and yaw (radians counterclockwise from +X) before stepping, including the onset and end of the arc. A controller must translate the curvature command into its own leg motions.

The adult Triceratops runner records time, trunk position, yaw, sole centers, foot names and normal loads. To reproduce the 5 m left turn and independently evaluate the recorded path, run the following from the repository root. [Turn runner](../../triceratops_horridus/anatomical/reference/check_turns.py)

```sh
python -m environments.triceratops_horridus.anatomical.reference.check_turns --case left --trace-dir /tmp/turns
```

```python
import numpy as np

from environments.shared.motion.turn_metrics import circular_path_metrics
from environments.triceratops_horridus.anatomical.reference.courses import TURN_COURSES

course = TURN_COURSES["left"]
with np.load("/tmp/turns/turn_left.npz") as trace:
    time = trace["time"]
    first = np.argmin(abs(time - course.entry_s))
    last = np.argmin(abs(time - (course.entry_s + course.turn_s)))
    arc = slice(first, last + 1)
    result = circular_path_metrics(trace["trunk"][arc, :2], trace["yaw"][arc], course.radius_m)
print(result["heading_change_deg"], result["rms_radial_error_m"])
```

The first recorded arc position, its heading and the signed radius define the reference circle. Body heading change and angular travel around that circle are separate outputs. Check both to distinguish a pivot in place from forward progress through the bend. The exit segment tests whether the body keeps walking along its new heading. [Turn measurements](turn_metrics.py)

## Choose species-specific limits

Set course radius, entry time, slope and obstacle size for the animal's stride and body scale. Specify which contacts count as support, the minimum clearance for a step, expected footfall order and acceptable pad slip and path error. For example, the Triceratops tests look for sustained three-foot support and a lateral-sequence walk. A biped needs its own support and phase criteria. Keep thresholds, reported results and any controller adjustments with the species so the same physical measurements can serve different gaits. [Triceratops course definitions](../../triceratops_horridus/anatomical/reference/courses.py) · [Triceratops terrain checks](../../triceratops_horridus/anatomical/reference/check_terrain.py)

## Add another glider

The [Quetzalcoatlus trial](../../quetzalcoatlus_northropi/README.md) starts with a free root in midair.
Each animal owns its dimensions, mass distribution, initial velocity, controls and wing parameters.
Use [aerodynamics.py](aerodynamics.py) for the air forces.

1. Place a MuJoCo site at each panel's centre of pressure. Point the site's +X forward along the chord
   and +Z toward the upper surface on **both** wings. Mirror the hinge axes as appropriate. Keep
   MuJoCo's global density and viscosity at zero to avoid counting fluid forces twice.
2. Give each site a `Wing` with its area in m², lift slope per radian, normal coefficient limit,
   profile drag coefficient and induced drag factor. Supply the tuple to `Air(model, wings)`.
   The default density is 1.225 kg/m³. Use `model.opt.wind` for uniform wind in world m/s.
3. Set controls and call `air.step(data)` for each physics step. The helper uses MuJoCo's split
   step, which excludes RK4. Call `mujoco.mj_forward(model, data)` before reading post-step positions.
   Read `air.generalized_force` for the wing contribution to the last step in velocity coordinates.
   Repeat the same initial state with neutral controls and with `Air(model, wings, density=0)`.
   Check the vacuum trajectory against gravity and compare the other paths at half the timestep.

The site's through-air velocity projected into the chord plane is `(u, w)`. For nonzero speed
`V = hypot(u, w)`, let `s = −w/V` and `c = u/V`. The bounded normal coefficient is
`N = clip(lift_slope × s, −lift_limit, lift_limit)`. The lift coefficient is `N × c`.
Drag is the profile coefficient plus the induced factor times squared lift coefficient. Beyond the
limit we add `abs(N) × max(0, abs(s) − lift_limit/lift_slope)` to drag. This keeps the force finite
at broadside incidence. It does not predict stall. Lift acts along `(s, c)`, drag along `(−c, s)`,
both scaled by `0.5 × density × V² × area`. At zero speed both vanish. Applying each force at its
moving site produces the corresponding joint and root moments. There is no spanwise load or wake model.

### Connect the flight tasks

For [aerial training](../../quetzalcoatlus_northropi/README.md#train-the-aerial-behaviors), implement
the `FlightPlant` interface and add a `Glider` entry in [aerial.py](aerial.py). List the species in [aerial_config.py](aerial_config.py). The first example
uses a free `torso` root, +X forward, +Y left and +Z up in still air. See the
[species adapter](../../quetzalcoatlus_northropi/anatomical/env.py).

- `start(bank)` resets the model with the reference forward speed and a bank in degrees. Positive
  bank raises the left wing. Use a measured glide to choose the target speed, sink and command range.
- `advance(action)` applies left and right pitch commands in [−1, 1] for one decision and refreshes
  the MuJoCo state. Zero action holds the reference pitch. Set the decision interval to a whole
  number of physics steps that divides 0.1 s. The roll test uses a torque about world X for
  0.1 s starting at 1 s. Adjust its magnitude for the new model.
- Put the XML in the anatomical package’s `assets/` directory alongside the skins. Keep `glide.py` and `env.py` in the package. Include any additional physics sources
  in the [checkpoint checks](train_aerial.py). Validate the operating range and mirrored starts
  before interpreting the results or exposing the species in the notebook.

Use the following probe from a checkout to inspect the first decision. Omitting reset options
samples a seeded training scenario. Supplying any option fixes the other values at level flight,
zero disturbance, reference speed and straight ahead.

```python
from environments.shared.motion.aerial import AerialEnv, Task

task = Task("quetzalcoatlus_northropi", "follow_direction")
with AerialEnv(task) as env:
    obs, info = env.reset(seed=0, options={"speed_m_s": 23.5, "course_deg": 2})
    obs, reward, terminated, truncated, info = env.step([0, 0])
    print(info["course_error_deg"], info["heading_deg"], info["sideslip_deg"])
```

### Score a glide

All four tasks share an observation layout. The torso quaternion, joint angles and MuJoCo velocities
are followed by three errors, each measured value minus its target. These are airspeed in m/s,
downward speed in m/s and wrapped course in radians. A positive target course points left.
The reported angles in `info` are in degrees. Course follows centre-of-mass velocity over the
ground. Heading follows the torso. Sideslip measures sideways air velocity relative to the body.

For *Quetzalcoatlus*, Hold and Recover target 24 m/s straight ahead. Hold starts within 1° of
level. Recover samples either a bank of 2.5° to 5° on either side or a ±250 N·m roll pulse
from level. Locomote and Follow Direction start within 1° and draw a speed in [23.5, 24.5] m/s.
Follow Direction also draws a course in [−2°, 2°]. Commands remain fixed throughout each
four-second glide. All tasks target a sink rate of 1.7 m/s.

Each decision earns `exp(−cost)`. Sum the squared speed, sink and course errors and sideslip
after dividing each by its scale (0.75 m/s, 1.5 m/s, 2° and 8° respectively). Add
`10 × (1 − cos(tilt))` and 0.05 times the sum of squared actions. Locomote and Follow Direction
also add `3 × max(0, energy_loss_m) / max(1, along_m)`. The denominator measures distance along
the requested course. Slowing down can reduce descent, so we count the loss of translational
kinetic energy as an equivalent height.

```text
energy_loss_m = height_lost + (initial_speed² − current_speed²) / (2 × gravity)
```

This estimate excludes rotation, joint motion and actuator work. Reaching the ground, tilting
past 45° or moving slower than 15 m/s along the requested course ends a trial with zero reward
for that step. The time limit truncates a flight after 80 decisions.

The [evaluation](flight_evaluation.py) uses fixed, mirrored cases and retains early failures.
`settled_since_s` gives the start of the final uninterrupted tracking interval, or null if it
lasted under 0.5 s or the trial failed. During that interval no pulse may be active. The absolute
limits are 1° of bank, 0.75° of course error, 5° of sideslip and 0.75 m/s of sink error. The speed
error limit is 0.5 m/s for Hold and Recover and 0.2 m/s for the other tasks, keeping adjacent speed
targets distinct. Mean speed and course errors use absolute values. Compare returns within one
task. These limits are provisional diagnostics.

## Add another fully submerged animal

Include [still_seawater.xml](still_seawater.xml) in the species MJCF. It sets the fluid density (1,025 kg/m³),
dynamic viscosity (0.00105 Pa·s), and zero current. MuJoCo applies these properties globally. A dry robot or
a land animal uses its own scene. A seafloor crawler can combine this water with physical terrain and contact
measurements. A shoreline or partial submersion needs a separate treatment of the displaced volume and drag
of the immersed parts.

The species owns the body, masses, buoyancy assumptions, fluid geoms, and actuators. Specify ellipsoid
fluid forces on body or appendage geoms where appropriate. Give decorative overlapping geoms zero
fluid coefficients when a body already has a hydrodynamic proxy. A skin without a geom adds neither
mass nor water force. The web between the arms of *Nanaimoteuthis* is drawn that way, so its weight and
its drag are missing. For the reference swimmer, gravity
compensation cancels 99.95% of each link's weight at its center of mass. A model with measured displacement
and a separate center of buoyancy should apply that force and torque explicitly.

For a free swimmer with local +X forward, pass its swimming-root body name, fin or limb controller, and
duration to [sample_swimmer](open_water.py). For the paired-fin reference, construct the model with
`load_swimmer()` and pass `step=AddedMass(model).step` from [hydrodynamics.py](hydrodynamics.py)
to include the water acceleration reaction. The trace records the whole subtree's center of mass, body heading,
contacts and poses; its metrics use the initial horizontal heading and report depth excursion separately.
Keep propulsion tests, turning targets and pass criteria with the animal. Walking footfall and clearance
criteria remain appropriate for terrestrial walking. See the [paired-fin swimmer](../../nanaimoteuthis_haggarti/README.md)
and the [MuJoCo fluid-force reference](https://mujoco.readthedocs.io/en/3.10.0/computation/fluid.html).
