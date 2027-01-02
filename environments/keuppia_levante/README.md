# Keuppia levante

## Train in open water

*Keuppia* swims freely in still seawater. A simulated mantle jet provides thrust, and three tendons
bend the forward arm. The other seven arms remain flexible. The [open-water model](OPEN_WATER.md)
describes the hydrodynamics and the assumptions behind the propulsion system.

The [2026-12-26 body revision](../../docs/reviews/KEUPPIA_PROPORTIONS_2026_12.md)
changed the arm layout. Start a fresh run. Checkpoints from the earlier body are incompatible.

In the [Colab notebook](../../notebooks/sb3_training.ipynb), choose
`SPECIES = "keuppia_levante"`, `EMBODIMENT = "anatomical"` and `BEHAVIOR = "hold"`.
Keep `RUN_KIND = "certify"` and Drive enabled. Run `MODE = "preflight"`, then `MODE = "train"`.
[GitHub Actions](../../docs/SB3_TRAINING.md#train-with-github-actions) offers the same stages.
Read `reports/summary.md` under `logs/keuppia_levante/anatomical/ppo/<run_id>/`.
A verified pass unlocks the next [swimming task](../shared/motion/SWIMMING.md#certify-a-swimmer)
in order from Hold to Recover, Locomote and Follow Direction.

A blank Hold budget requests 11,000,000 steps and can take hours. For one independent PPO
update, choose `RUN_KIND = "screen"` and `TOTAL_TIMESTEPS = 5120` or run the command below.
The direct trainer only screens policies. Its default directory is
`logs/keuppia_levante/anatomical/ppo_screen/<run_id>/`. Use `--output` to choose another.

```bash
python -m pip install -c constraints.txt -e ".[train]"
python -m environments.shared.motion.train_marine keuppia_levante --behavior hold --timesteps 5120
```

Read `reports/summary.md` in the run directory to compare the trained policy with neutral controls
at 2 ms and 1 ms. The [shared swimming tasks](../shared/motion/SWIMMING.md) describe what each behavior
measures. These screens do not certify a policy.

## Historical tabletop arm trial

This dry, fixed-base reference models a life-size *Keuppia levante* with eight flexible arms.
Three pull-only spatial tendons actuate the forward arm. The other seven bend passively at
their joints under gravity and surface contact. The replay shows the active arm curling
across the deck, followed by an opposing tendon pull and release.

[Animal profile](https://mesozoiclabs.com/animals/keuppia_levante) · [Aquatic modeling guide](https://mesozoiclabs.com/docs/aquatic-models)

![Scripted tabletop arm trial](anatomical/arm.gif)

### Reproduce the trial

From the repository root with the project dependencies installed, run:

```bash
python -m environments.keuppia_levante.anatomical.validate
MUJOCO_GL=egl python -m environments.keuppia_levante.anatomical.render --output /tmp/keuppia-arm.gif
python -m mujoco.viewer --mjcf=environments/keuppia_levante/anatomical/assets/keuppia_levante_anatomical.xml
```

The first command steps a six-second scripted trial, prints its measurements, and exits
nonzero if a check fails. The second renders that trial to a GIF on a headless Linux
host with EGL. The third opens the standalone model with MuJoCo's actuator
sliders. Increasing a slider applies tension in newtons to one line.

To regenerate the self-contained MJCF after a change of the generator, install the test extra,
which brings SciPy, and run the build script:

```bash
python -m pip install -c constraints.txt -e ".[test]"
python -m environments.keuppia_levante.anatomical.build
```

### Body and mechanism

The lengths follow the holotype, MSNM i26320a, the only fossil of this species known to us that
shows the outline of body and arms. On its photograph the body measures 112 mm from the rear end
to the eyes and 128 mm to the mouth. The four arms that reach a tip measure 180 to 194 mm from the
mouth. The published drawing dots their outer ends, so the tips are inferred. Every arm of the model
measures 187 or 189 mm. The fossil is pressed flat and 63 mm wide. The model is 50 mm wide, an
estimate for the living animal, and 42 mm high, which is a choice.
[Evidence and decisions](../../docs/reviews/KEUPPIA_PROPORTIONS_2026_12.md)

The text of the [original description of 2009](https://doi.org/10.1111/j.1475-4983.2008.00828.x)
could not be opened for this model. It is quoted with a mantle of 112 × 63 mm, arms of about 202 mm
and a thickness of 10 mm at their bases. The arms fit this length when they are counted from the
eyes.

Stretched out, the animal measures 316 mm. The model sits with its mouth down and its head bent over
it, so the rear end and the tip of the forward arm lie 299 mm apart along the model's x-axis. The
arms stand in four mirrored pairs around the mouth, and each measures 172 mm from its first joint.
The forward arm points straight ahead, and the others are molded with different curls. The places of
the pairs, the skin color, poses, stiffness, damping and deck friction are modeling choices.

Each arm has ten tapering segments with two bending axes per joint. On the active arm,
the three lines enter fixed guides at the root, follow separate guides 120° apart
around the centerline, and anchor roughly 14 cm beyond the first joint. The terminal 3.5 cm
bends passively. Positive commands pull a line. The simulation applies idealized
tensions at the root and leaves winch dynamics, cable stretch, and sheath friction
for hardware calibration. The body stays fixed to the deck.

The suckers are decorative and collide with nothing, so those of an arm that lies on the deck sink
into it by up to 0.6 mm. Arms and body do not collide with each other either. The first links of the
two hind arms reach up to 6.2 mm into the simulated body.

### Visible anatomy

The holotype preserves eight arms of similar length. A second fossil, LI2011, shows arms with two
rows of suckers in ultraviolet light. The original description is said to call the rows parallel.
On the photograph of LI2011 one row lags behind the other by about a third of the spacing, and the
model follows it. Each arm carries 196 round suckers, up to 4.9 mm wide near the mouth and 2.0 mm
wide 90 mm from it. Their number and sizes are estimates. Mantle and head form one surface without
a neck, as on the holotype. No fossil shows a web or the outline of a fin, and the model has
neither.

The eyelids, the level pupils, the lips and the funnel on the animal's right follow living
octopuses. The rust-colored mottling, the highlights on the eyes and the resting curls are artistic
choices. Each visible arm and its suckers bend across the physical links. The links carry the mass
and contacts, and three tendons bend the active arm. Select the `portrait` camera in the
MuJoCo viewer for a close view of the eye and crown.
[Common octopus pupil study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7530272/) · [MuJoCo surface generator](anatomical/surface.py)

![The earlier and the present body side by side: the whole animal, the head and eye, and the suckers around the mouth from below](../../docs/media/keuppia_levante-comparison.webp)

### Measured result

The 0.376 N pull on line A displaces the tip **123.6 mm** from its settled location
and shortens the line by **2.93 mm**. Lines B and C each apply up to 0.176 N during
return. Once all lines are released, the tip ends **1.73 mm** from its starting
position. The outer six links of the arm slide across the tabletop during the maneuver. The simple
checks require 50 mm of displacement, 0.5 mm of line shortening, a final error under
10 mm, and a finite state with zero MuJoCo warnings. These thresholds describe this
unloaded demonstration. [Full trial output](anatomical/assets/validation.json)

The result depends on the friction of the deck, which has a coefficient of 0.5. Of the coefficients
from 0.26 to 1.00, tried in steps of 0.01, those from 0.43 to 0.58 and from 0.78 to 1.00 bring the
tip back within 10 mm. With the others it ends up to 26 mm from its start. The pulls follow from the
stiffness of the joints ([validate.py](anatomical/validate.py)) and were not tuned for this trial.

The trial uses MuJoCo's default soft contacts, which let a loaded arm creep across the deck at
a speed proportional to its load. The return error is therefore the 6 s value of a tip that is
still moving about 1 mm/s. The tip passes its starting point at 8.5 s and lies 1.6 mm on the other
side at 20 s. With near-rigid Coulomb friction (`impratio` 1000) the arm stops about 2.4 mm from its
start and stays there; the displacement and shortening change by less than 2%. With that friction, a
tip slowly released from a 0.22 N pull rests about 18 mm from neutral, so no single tension maps to
one position. The deck holds the inner joints back, and most of the curl happens in the outer ones.
These deck contact measurements apply only to the dry trial. The
[physics review](../../docs/reviews/CEPHALOPOD_PHYSICS_REVIEW_2026_12.md) explains the creep with
numbers of the earlier body.
