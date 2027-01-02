# Stegosaurus stenops

This MuJoCo model shows a young adult *Stegosaurus*, 5.70 m long and 1,560 kg heavy. Its proportions follow the skeleton NHMUK PV R36730 in London, known as Sophie. A script walks it slowly over level ground. The body moves freely, and only the feet hold it up and push it forward.

The animal got a new body on December 27, 2026. The [review of the new body](../../docs/reviews/STEGOSAURUS_PROPORTIONS_2026_12.md) explains what was wrong with the first one and what the evidence says. The measurements below describe the scripted walk. You can also [train a policy](#train-a-walking-policy) to adjust the motor commands.

![The whole animal from its right side, and below it the head, a forefoot and a hind foot](anatomical/anatomy.jpg)

## What the body follows

| Feature | Model | Basis |
| --- | --- | --- |
| Beak to tail tip, along the ground | 5.70 m | The describers of the skeleton give 5.5 to 6 m |
| Head | 0.375 m | Length of the skull that Lautenschlager et al. 2016 put together on the computer from CT scans of its loose bones |
| Hip joints and shoulder joints, height | 1.48 m and 0.84 m | Estimated. The scanned skeleton was set in a standing pose |
| Hip to knee, knee to ankle | 0.767 m, 0.520 m | Estimated between the joint centers on the scan. The thigh bone itself is 0.868 m long and the shin bone 0.498 m |
| Shoulder to elbow, elbow to wrist | 0.355 m, 0.3845 m | Estimated in the same way. The upper arm bone itself is 0.450 m long and the radius 0.312 m |
| Plates | 19 in two rows. The highest measures 0.616 m from its lower edge and ends 2.38 m above the ground | Outlines from photographs of the bones. 18 were found, and number 14 is chosen |
| Tail spikes | Two pairs near the end of the tail | Lengths measured on the bones, directions estimated |
| Soles, length × width | 0.195 × 0.290 m in front, 0.330 × 0.297 m behind | Estimated from foot bones, a replica hand, the hand bones of two other skeletons and footprints thought to be of stegosaurs |
| Weight | 1,560 kg | Estimated for this skeleton by Brassey et al. 2015, with a 95% prediction interval of 1,082 to 2,256 kg |

Not all of this is known from bones. Among the replicas in the mounted skeleton are the head, the left foreleg, both hands, the left hip blade and tail vertebrae 4 to 19. The real skull is preserved in about 50 loose bones, which the museum keeps apart. No bone of a hand was found. The muscle and skin round the bones are estimates. The depth of the belly, the height of head and tail, the lean of the plates, the extent of the horn on beak and hooves, and the color are chosen. Plates and spikes show the bare bones, without the horn that probably covered them in life.

The body is drawn from three tables. [`cross_sections.csv`](anatomical/assets/cross_sections.csv) holds the cuts through tail, trunk and neck, [`plate_outlines.csv`](anatomical/assets/plate_outlines.csv) the plates and [`sole_outlines.csv`](anatomical/assets/sole_outlines.csv) the soles. They rest on the photographs and the surface scan of Maidment, Brassey and Barrett 2015 ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The first lines of each file say what was changed.

Sources: [bones, plates and surface scan](https://doi.org/10.1371/journal.pone.0138352) · [skull](https://doi.org/10.1038/srep26495) · [weight](https://doi.org/10.1098/rsbl.2014.0984) · [weights of the parts and center of mass](https://doi.org/10.1111/brv.70026) · [hand](https://doi.org/10.4202/app.2009.1105) · [footprints thought to be of stegosaurs](https://doi.org/10.1038/s41598-024-64298-9)

## Mechanics

Each leg has four joints with motors: two at the hip or shoulder, one at the knee or elbow and one at the ankle or wrist. `WalkController` in [`walk.py`](anatomical/walk.py) plans where each foot stands on the ground, solves the angles of the leg for each step and sends every motor a torque within its limit. It shifts the trunk sideways toward the hind leg that stays on the ground. Neck and tail have eight joints without motors, held by springs and damping.

[`masses.py`](anatomical/masses.py) computes the weight of each part from its volume and the density of its tissue. Muscles are not modeled. The parts of the body do not collide with each other, only with the ground. The order of the steps, the length of a stride and its timing are choices for a steady walk.

## Train a walking policy

Choose `stegosaurus_stenops`, `anatomical` and `locomote` in the [SB3 notebook](../../notebooks/sb3_training.ipynb)
or [GitHub Actions](../../.github/workflows/train.yml). To train locally for one rollout, run

```sh
python -m pip install -c constraints.txt -e ".[train]"
python -m environments.shared.train --species stegosaurus_stenops --embodiment anatomical run --mode train --behavior locomote --total-timesteps 168
```

The [PPO settings](../../configs/stegosaurus_stenops/anatomical/walk.toml) default to 3,360 decisions.
A local run saves the policy, observation statistics and scores under
`logs/stegosaurus_stenops/anatomical/ppo_screen/<run_id>/`. The screen measures tracking on a level floor.

The [Gymnasium task](anatomical/env.py) has ID `MesozoicLabs/StegosaurusStenops-Anatomical-v0`.
One episode lasts 8.4 seconds, including one second to settle and four strides. Every 50 ms the
policy can adjust each of 16 motor torques by up to 5% of its limit. The combined torque stays
within that limit. Zero action reproduces the scripted controller.

The 64 observations include the torso position error, orientation, joint angles, velocities,
stride phase and elapsed fraction of the episode. Reward favors staying upright and following
the planned torso path with small adjustments. A tilt over 45° or a torso height below 0.6 m
ends the episode with zero reward.

## Measured balance and walking

MuJoCo 3.10.0 steps the model at 500 Hz, and a copy of the state is measured at 100 Hz. In one trial the animal stands for 5 s and is measured from 2.00 to 4.99 s. In the other it walks for 60 s and is measured from 4.00 to 59.99 s. [All measurements](anatomical/assets/validation.json)

| Measurement | Result |
| --- | --- |
| Standing | All four feet carry weight, the hind feet 65.8% of it. The center of mass lies at least 34.3 cm inside the edge of the area between the feet. A foot creeps by at most 0.71 mm. |
| Way | 13.92 m at 0.249 m/s. In 121 landings the order was always right hind, right fore, left hind, left fore. |
| Stride | 0.46 m in 1.85 s for each foot. The left and right feet stay at least 0.552 m apart in front and 0.505 m behind, measured under the wrists and ankles. |
| Swing and stance | At the top of its swing a foot clears the ground by at least 7.22 cm in front and 7.25 cm behind. Each foot is on the ground for 76.8 to 78.4% of a stride. |
| Support | Three feet carry weight in 92.95% of the samples and four in the others. The hind feet carry 68.2% on average. |
| Balance | The center of mass is above the area between the feet on the ground in every sample. The closest it comes to the edge is 1.6 mm. During the first step of the right hind foot, before this measurement begins, it lies up to 8 mm outside. |
| Slip | For 95% of its loaded time each foot slides at no more than 1.11 cm/s. |
| Trunk | It moves up and down by 6.7 mm and from side to side by 19.7 cm. Over the whole walk it pitches by at most 0.33° and rolls by at most 0.62°. The beak stays at least 0.969 m above the ground and the tail tip 1.309 m. |
| Joints and motors | No joint passes its stop. The highest demand on a motor is 79% of its limit in the first 4 s and 70% afterwards. |
| Ground | Only the feet touch the ground. The visible soles stay at least 1.0 mm above it, and the hidden pads sink into it by up to 1.6 mm. |

![Weight on each foot, height of each foot above the ground, and distance of the center of mass from the edge of the area between the feet on the ground, over two strides](anatomical/gait.png)

Two walks of 24 s began with the body rolled by 2° to the left or right. Two more ran on floors with a friction coefficient of 0.65 and 0.85 instead of 1. All four passed the 21 checks of [`validate.py`](anatomical/validate.py), as the two trials above did, and covered 4.95 to 4.96 m in the 20 s that were measured.

A foot counts as loaded when it carries more than 1% of the body weight. A landing counts only after a swing of more than 5 mm above the ground, so a planted foot that is unloaded for a moment does not count twice. Slip is the speed of the contact point along the ground, weighted by the force on it. The area between the feet on the ground is drawn round all contact points that carry more than 1 N, so it also counts a foot that carries less than 1% of the weight.

The walk is slower than that of the living animal, which probably took strides of 1.15 m at 0.575 m/s. The feet of the model point straight ahead. The living animal probably turned them outward, as a trackway suggests. This trackway and the footprints behind the soles and the strides are thought to be of stegosaurs. Most of them are of the type *Deltapodus*. Relatives of *Dacentrurus*, another stegosaur, most likely made such prints, but the available data cannot confirm it ([Guillaume et al. 2022](https://doi.org/10.21695/cterraesj.v20i1.437)). No trackway is known that surely belongs to *Stegosaurus*. Slopes, turns and rough ground were not tried, apart from one [mound of 3.5 cm](../shared/motion/README.md). The [review](../../docs/reviews/STEGOSAURUS_PROPORTIONS_2026_12.md#limits) lists all limits.

## Run from a source checkout

Install the project with `python -m pip install -c constraints.txt -e .`, then use these commands from the repository root. The first two open a window and need a display.

```bash
python -m environments.stegosaurus_stenops.anatomical                       # live walk
python -m environments.stegosaurus_stenops.anatomical --stand               # live stance
python -m environments.stegosaurus_stenops.anatomical.validate              # checks and measurements as JSON, no display needed
python -m environments.stegosaurus_stenops.anatomical.validate --walk-seconds 60
python -m environments.stegosaurus_stenops.anatomical.validate --walk-seconds 24 --roll-deg 2
```

Close the window or press Escape to stop. To look at the resting model in another MuJoCo application, open `anatomical/assets/stegosaurus_stenops_anatomical.xml` with `limb_skins.xml` beside it. The motors move only when the Python script drives them. After a change of the tables or of the code that draws the body, write both files again with `python -m environments.stegosaurus_stenops.anatomical.build`.

The pictures and the film need the visualization extra, `python -m pip install -c constraints.txt -e ".[viz]"`. `MUJOCO_GL=egl` is for Linux without a display.

```bash
MUJOCO_GL=egl python -m environments.stegosaurus_stenops.anatomical.render --image anatomy.jpg --video walk.mp4
MUJOCO_GL=egl python -m environments.stegosaurus_stenops.anatomical.render_review gait
```
