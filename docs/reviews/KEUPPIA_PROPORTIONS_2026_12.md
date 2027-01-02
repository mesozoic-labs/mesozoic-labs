# Keuppia levante at the lengths of its holotype

**December 26, 2026 · MuJoCo 3.10.0 · model without a plant revision**

The small octopus has a new body. Its lengths follow the holotype, the only fossil of this species known to us that shows the outline of body and arms. From the rear end to the eyes it measures 112 mm (98 mm before), and its arms measure 188 mm from the mouth (218.5 mm). The body is 50 mm wide (63 mm), an estimate for the living animal, which was narrower than the flattened fossil. Eight arms stand in four mirrored pairs, and each carries 196 suckers in two rows (102). The simulated swimmer weighs 186 g (239 g). In the tabletop trial the tip of the arm moves 124 mm (107 mm) and ends 1.7 mm from its start (1.3 mm). No policy has been trained on this body. Decision D-D90 in the [recipes plan](../BEHAVIOR_RECIPES_PLAN.md) records the change.

![Previous and revised body at one scale, from the side and from above. A solid line shows the living mantle and head by the evidence, a dashed line the ellipsoid of the simulated body](keuppia_levante_2026_12/anatomy.webp)

## What is known and what is not

*K. levante* lived about 95 million years ago in the sea that covered today's Lebanon. Two fossils of this species could be traced.

- **The holotype, MSNM i26320a,** comes from Hadjoula and is kept in Milan. It shows the outline of the mantle, the head and eight arms. Four arms can be followed to a tip, two end in a curl and two cannot be followed to their ends. The eye capsules, the ink sac and two blades of the inner shell are preserved as well.
- **LI2011** comes from Hakel and is kept in Linz. In ultraviolet light it shows arms with two rows of suckers.

Both are pressed flat. Lengths can be measured on them, thickness cannot. How wide and high the living body was, how thick its arms were and what it weighed are estimates or choices, made with the help of living octopuses. No fossil shows a web, a funnel, the outline of a fin, the surface of the skin or its color. Nobody knows how the animal held its arms or how it swam.

The scale of the holotype is known to about 3%. The ruler beside the fossil gives a mantle length of 110 mm, and the original description is quoted with 112 mm. This review uses 112 mm, and every length read from the photograph carries this uncertainty.

## What was wrong

These features of the earlier body (commit `e9f6c797`) disagree with the fossils or with living octopuses.

- **Short body.** It measured 98 mm from the rear end to the eyes. The fossil has 112 mm (109 to 116). The earlier model used the quoted 112 mm as the length of mantle and head together. On the photograph this length ends between the eyes, where the mantle length of an octopus is always taken.
- **Long arms.** They measured 202 mm from the first joint, which makes 218.5 mm from the mouth. The fossil has 188 mm from the mouth (180 to 195). The quoted length of about 202 mm fits the photograph when it is counted from the eyes. Together the two errors made the stretched animal 332 mm long instead of 316 mm. The 316 mm given for the earlier model were its length at rest, from the rear end to the tip of the straight arm.
- **A body as wide as the flattened fossil.** It was 63 mm wide, the width on the stone. The estimate for the living body is 50 mm (43 to 63). The old value is the upper end of this range and holds only if the body did not spread at all when it was pressed.
- **Widest place too far forward.** It lay 47 mm from the rear end. On the fossil it is 40 mm (36 to 45).
- **Arms without pairs.** One arm stood on the midline, four on the left and three on the right. The fossil shows four pairs.
- **Arms inside each other.** At rest, six pairs of links of neighboring arms overlapped by up to 1.9 mm.
- **Suckers.** Each arm carried 102 of them. The estimate is 196 (132 to 282). At 90 mm from the mouth they were 3.3 mm wide, and the estimate is 2.0 mm, 30% either way. The size of the largest ones agreed with the estimate.
- **Eye opening.** It was 5.4 mm high. Living octopuses suggest 8 mm (6 to 10).
- **Funnel.** About 10 mm of it stood outside the body, and nearly all of that lay inside the base of an arm. Living octopuses suggest a free funnel of 21 mm (13 to 34).

The thickness of the arms, the narrowest place of the body and the pupil were inside their ranges.

## Evidence

"Measured" means read off a photograph of a fossil. "Estimated" means computed, taken from living octopuses or known only second-hand. "Chosen" means that nothing settles the value. The numbers of the life-size sculpture of this animal are in the file `keuppia_levante/sculpt/adult.json` of the [skins repository](https://github.com/mesozoic-labs/mesozoic-skins), with their sources and our confidence in them.

| Feature of the living animal | Value | Range | Basis |
| --- | --- | --- | --- |
| Rear end to the middle between the eyes | 112 mm | 109–116 mm | Measured on the photograph of the holotype (Fuchs 2020, figure 31). 110 mm by the ruler beside it |
| Rear end to the mouth | 128 mm | 124–132 mm | Measured on the same photograph. 125 mm by the ruler |
| Arm, mouth to tip | 188 mm | 180–195 mm | Measured along the labeled drawing of 2009 laid over the photograph. The four arms that reach a tip are 194, 187, 180 and 188 mm long. Their mean is 187 mm, or 182 mm by the ruler, and 188 mm was kept. The drawing dots the outer 3 to 63 mm of these arms, so the tips themselves are inferred |
| Whole animal, stretched out | 316 mm | 304–327 mm | Estimated. The sum of 128 and 188 mm |
| Order of the arms | Four pairs | | Measured on the holotype. The places of the pairs around the mouth are chosen |
| Mantle, width on the stone | 62.6 mm | 60.8–64.5 mm | Measured on the same photograph |
| Mantle, living width | 50 mm | 43–63 mm | Estimated. The flattened mantle made round again with the same girth. Living octopuses are broader for their length, so anything from 50 to 58 mm would be as defensible (Amor et al. 2014, González-Gómez et al. 2018, Zheng et al. 2022) |
| Mantle, living height | 42 mm | 36–53 mm | Chosen. 0.84 of the width |
| Widest place, from the rear end | 40 mm | 36–45 mm | Measured on the holotype |
| Narrowest place, behind the eyes | 0.70 of the widest | 0.66–0.74 | Measured on the holotype. There is no neck |
| Volume of mantle and head | 142 cm³ | 100–212 cm³ | Estimated from these widths and heights |
| Arm, width at the base, a quarter, half and three quarters of its length | 9.4, 8.5, 5.4 and 3.6 mm | 8.6–10 mm at the base | Estimated from the widths in the drawing of 2009. The 10 mm quoted from its text are second-hand |
| Eyeball | 15 mm | 14–15.6 mm | Estimated from the two eye capsules in the same drawing, 14.2 and 15.6 mm long |
| Eye opening, width × height | 10.5 × 8 mm | 9–12.8 × 6–10 mm | Estimated from living octopuses (Hanke and Kelber 2020, Allen et al. 2014) |
| Pupil, width × height | 7.2 × 1.2 mm | 6–9 × 0.5–1.9 mm | Estimated from living *Octopus vulgaris* by day (Hanke and Kelber 2020, Soto et al. 2020) |
| Rows of suckers | 2 | | Measured on LI2011 (Donovan and Fuchs 2016, Fuchs et al. 2021) |
| Largest sucker | 4.9 mm wide, 19 mm from the mouth | 30% either way | Estimated from the 5 mm quoted from the original description, arcs of 4.2 mm on the photograph and discs of 3.0 mm on LI2011 |
| Sucker 92 mm from the mouth | 2.0 mm wide | 30% either way | Estimated from the same curve |
| Suckers on an arm | 196 | 132–282 | Estimated. Follows from sizes and spacing. Living octopuses have 103 to 302 (Amor et al. 2014, González-Gómez et al. 2018, Zheng et al. 2022) |
| Lag of the second row behind the first | 0.33 of the spacing | 0.08–0.5 | Estimated. 0.31 and 0.34 on LI2011, 0.08 to 0.21 in the drawing of the holotype |
| Height of the suckers over the arm | 0.65 of their width | 0.4–1.0 | Chosen |
| Funnel outside the body | 20.8 mm long | 13–34 mm | Chosen after living octopuses (Jiménez-Badillo et al. 2021, Zheng et al. 2022) |
| Web between the arms | 20 to 28 mm deep | 15–40 mm | Chosen. None is preserved, and between the arms of the holotype bare rock begins 24 to 43 mm from the mouth |
| Weight on a scale | 170 g | 95–245 g | Estimated. No published weight of a *Keuppia* was found |
| Mass that moves, with the water in the mantle | 204 g | 130–290 g | Estimated |
| Weight in water, share of the weight in air | 1% | 0.9–5.4% | Estimated from the density of squid tissue (Becker and Warren 2015, abstract only) |
| Cruising speed | 0.12 m/s | 0.08–0.19 m/s | Estimated. 1.5 mantle lengths with each jet, as in a film of a living *Octopus vulgaris* (Amodio et al. 2021), and a jet every 1.35 s |

The sources disagree on two points. The original description is said to call the two rows of suckers parallel. Later papers by its first author and others call the rows of LI2011 alternating (Donovan and Fuchs 2016) and a zigzag (Fuchs et al. 2021). The model follows the lag measured on LI2011. The other point is the fins, discussed under [Decisions](#decisions).

## What changed

| Model | Earlier body | Present body |
| --- | ---: | ---: |
| Rear end to the eyes | 98 mm | 112 mm |
| Mantle, width × height | 63 × 49 mm | 50 × 42 mm |
| Widest place, from the rear end | 47 mm | 40 mm |
| Narrowest place, behind the eyes | 0.68 of the widest | 0.71 of the widest |
| Arm from the mouth, mean of eight | 218.5 mm | 188.1 mm |
| Arm from the first joint | 202 mm | 172 mm |
| Whole animal, stretched out | 332 mm | 316 mm |
| Rear end to the tip of the straight arm at rest, along x | 316 mm | 299 mm |
| Left arms on the ring around the mouth, from the front | 0, 58, 86, 116, 150° | 22.5, 67.5, 112.5, 157.5° |
| Right arms on the ring around the mouth, from the front | 31, 65, 105° | 22.5, 67.5, 112.5, 157.5° |
| Arm links that overlap at rest | Six pairs, by up to 1.9 mm | None, 3.36 mm apart or more |
| Suckers on an arm | 102 | 196 |
| Largest sucker | 4.9 mm wide | 4.9 mm wide |
| Sucker 90 mm from the mouth | 3.3 mm wide | 2.0 mm wide |
| Eye opening, width × height | 9.8 × 5.4 mm | 10.8 × 8.2 mm |
| Pupil, width × height in the middle | 8.2 × 1.4 mm | 7.2 × 1.2 mm |
| Funnel outside the body | 10 mm, nearly all inside an arm | 20 mm |
| Simulated ellipsoid of mantle and head | 112 × 63 × 50 mm, 185 cm³ | 128 × 50 × 42 mm, 141 cm³ |
| Mass of mantle and head / one arm | 189 / 6.2 g | 144 / 5.2 g |
| Mass of the whole swimmer | 239 g | 186 g |

The model shows an octopus that sits with its mouth down and its arms spread. Its head bends down to the mouth. The rear end and the tip of the straight arm therefore lie only 299 mm apart along x. Stretched out, the animal measures 316 mm: 112 from the rear end to the eyes, 16 from there to the mouth and 188 of arm. The 332 mm of the earlier body are counted in the same way.

The ring on which the arms stand is an oval of 28 × 36 mm, and the table gives their places as angles on it. Seen from the mouth, the present arms stand at 28, 72, 108 and 152° on either side.

The arms are counted from the back of the animal to its belly. `arm0` to `arm3` are the left arms I to IV, and `arm4` to `arm7` are the right arms IV to I. `arm0` still points straight ahead and carries the tendons, although its root now stands 6.9 mm left of the midline. `arm4` has moved from the left side to the right. Bodies, joints, sites, sensors and motors keep their names, number and order, so a policy still reads 340 numbers and sets four.

The arms keep their thickness of 10 mm at the first joint and their even taper to a tenth of it. Lids, lips and the profile of a sucker are chosen after living octopuses (for the sucker, Tramacere et al. 2013). The colors are an artistic choice, and the curls of the resting arms are a display pose.

The lengths stand in one table, [`proportions.py`](../../environments/keuppia_levante/anatomical/proportions.py). The simulated body and the drawn one both read it. [`test_keuppia_proportions.py`](../../environments/shared/tests/test_keuppia_proportions.py) measures both and holds them to the ranges of the evidence. Where the evidence gives no range, as for the ring on which the arms stand, it holds them to the value chosen here. The model has no plant revision. Its record is [`validation.json`](../../environments/keuppia_levante/anatomical/assets/validation.json), and a test now compares that file with a fresh run.

![Both bodies from above, from the left, from the front and at an angle from above, then the head and eye, and the suckers around the mouth from below](keuppia_levante_2026_12/views.webp)

## Decisions

- **The mouth is the middle of the ring on which the arms stand.** On the fossil the arms were measured from the mouth. The first joints stand 15 and 17 mm from it, so the 172 mm beyond them make arms of 187 and 189 mm.
- **The arms stay flat in one plane.** This is the pose of an octopus spread out on a table, and the swimmer uses the same body. A swimming octopus trails its arms behind it. The pose is no question of proportions and was left alone.
- **No web.** No fossil shows one.
- **No fins.** The authors read striped crusts on the shell blades of the holotype as the cartilage of fins, the diagnosis of the family lists fins (Fuchs 2020), and the related *Palaeoctopus* had them (Woodward 1896). Four points speak against them. No *Keuppia* shows the outline of a fin. The same crusts occur in *Styletoctopus*, which is described as finless. The first author of the original description said in 2009 that the new octopuses "didn't have these structures". A study of body shapes counts *Keuppia* among the animals without fins (Wang et al. 2026). We think small fins are slightly more likely than not. Leaving them out is defensible as well, and the model does so. The sculpted animal for the skins repository will carry small fins as a part that can be taken off, labeled as an inference. A web or fins could be added here later as drawn skins, without a change to the physics.
- **The funnel lies on the animal's right,** as before. The evidence puts it on the midline. A sitting octopus may hold it to one side, and there it shows clear of the table.
- **The suckers stand half their width above the arm.** The evidence recommends 0.65 and allows 0.4 to 1.0. The simulated arm is a row of capsules without suckers, so the suckers of an arm that lies on the deck sink into it, the high ones deeper. At the hold of the trial they now reach 0.6 mm into the deck.
- **Joints and pulls follow one rule.** A joint stands for the bending of the tissue along one link. A shorter piece of the same tissue bends less under the same moment. The links shrank from 20.2 to 17.2 mm, so the stiffness and damping of every joint and the pulls of the tabletop trial were multiplied by 20.2/17.2 = 1.174. The pulls were not tuned for the trial. The swimmer keeps its 0.16 N.

## The tabletop trial

Every row was measured on both bodies with the same script.

| Scripted pull and release | Earlier body | Present body |
| --- | ---: | ---: |
| Pull on line A, then on lines B and C | 0.320, 0.150 N | 0.376, 0.176 N |
| Tip moves (50 mm required) | 107.4 mm | 123.6 mm |
| Line A shortens (0.5 mm required) | 2.23 mm | 2.93 mm |
| Tip from its start after 6 s (10 mm allowed) | 1.26 mm | 1.73 mm |
| The same with near-rigid friction, `impratio` 1000 | 3.15 mm | 2.42 mm |
| Sum of the joint angles at the hold | 81° | 98° |
| The same without deck and weight | 131° | 126° |
| Friction coefficients at which the tip returns, of 0.26 to 1.00 | 0.29–0.34, 0.40–1.00 | 0.43–0.58, 0.78–1.00 |

Without deck and weight the two bodies bend alike to within 4%, as the rule for joints and pulls intends. On the deck the present arm curls farther. It is shorter and lighter and the pull is larger, so the friction of the deck counts only (172/202)³ = 0.62 times as much.

**The trial depends more on the friction of the deck than before.** The deck has a coefficient of 0.5. Coefficients from 0.26 to 1.00 were tried in steps of 0.01. Outside the ranges in the table the tip ends up to 26 mm from its start (16 mm on the earlier body). With a curl pull of 0.282 N instead of 0.376 N the trial would pass at every coefficient tried from 0.43 to 0.99, but at 0.5 the tip would move only 79 mm. This pull was not taken, because it would follow from no rule.

The 1.73 mm are a reading of a tip that still moves by about 1 mm/s. The tip passes its starting point after 8.5 s and lies 1.6 mm on the other side after 20 s. This creep is an [open issue](../KNOWN_ISSUES.md#marine-cephalopod-references--open-2026-12-cephalopod-physics-review). The passive arms no longer overlap, and the untouched model comes to rest. Between 30 and 60 s its arm tips move by at most 0.03 mm (7.8 mm before).

## The swimmer

| Swimmer | Earlier body | Present body |
| --- | ---: | ---: |
| Weight in water, 0.05% of the weight in air | 1.17 mN | 0.91 mN |
| Largest weight in water that the jet could carry | 0.64% | 0.82% |
| Upward command that holds the animal | 0.07801 | 0.06088 |
| Drift / tilt after 10 s of that command, unrounded | 0.04 mm / 0.02° | 0.02 mm / 0.01° |
| Speed at which the drag equals the whole jet | 0.050 m/s | 0.054 m/s |
| Fastest command, 0.04 m/s, as a share of it | 80% | 74% |
| Constant command of 0.645 forward, with the holding command upward: way in 4 s | 126 mm | 144 mm |
| The same after 10 s: depth lost / tilt | 70 mm / 35° | 81 mm / 33° |
| Bend of the arm in water at 0.16 N on line A | 61.5° | 50.9° |
| The same on lines B and C | 69.8° | 55.5° |
| Scripted push of the sensitivity sweep: way in 5 s | 181.6 mm | 204.6 mm |

The three lines along which the jet acts follow the rule written in [`swim.py`](../../environments/keuppia_levante/anatomical/swim.py), and their numbers were computed again for this body. The stiffer joints make the arm bend 17 to 20% less at the same pull.

**The scripted push now leaves the drift limit.** `swim_sensitivity` plays one fixed sequence of commands for five seconds to compare force models. It steers nothing and was never a trial of station keeping. In the reference case it now crosses the limit of 200 mm after 4.91 s. On the earlier body only ten times the weight crossed a limit. The limit stays as it is. None of the 76 trials of the sweep, which covers both swimmers, had a physics fault.

## Limits

- **Friction.** The tabletop trial works at the friction of the model and fails at some others, as shown above.
- **Hind arms in the belly.** The arms lie flat under the body, so the first links of the two hind arms reach up to 6.2 mm into its ellipsoid. The shared part is 1.8% of the ellipsoid (0.5% before). This part is counted twice in weight and drag. Arms and body do not collide, as before.
- **Drag.** At 0.124 m/s the drag on the resting shape is 78 mN. For an octopus of this size that trails its arms the evidence estimates 7.8 to 10.4 mN, with assumed drag coefficients. The model has 7.5 to 10 times as much (9 to 12 times before), because its arms spread and do not shield each other.
- **Weight in water.** The 0.05% are far below the 1% or more that is estimated for the living animal. The jet of 15 mN could not carry that.
- **Direction.** A positive `jet_forward` moves the animal with its arms ahead. Living octopuses jet with the mantle ahead. They can swim head first as well, but slowly: *Abdopus aculeatus* averages 0.11 m/s that way and 0.45 m/s when it jets (Huffard 2006).
- **Equal, conical arms.** On the fossil the arms stay thick over their first quarter and then thin quickly, and the lengths of the four measured ones lie up to 4% from their mean. The model stays within 1 mm of the estimated thickness.
- **Width.** 50 mm is the slender end of what the evidence supports equally well.

## What this breaks

- **Checkpoints of the earlier body are refused,** because the plant fingerprint changed. `--allow-plant-change` would load one, but it could not work as before. Of its 340 inputs, 280 describe the seven passive arms, which now stand in other places.
- **Older measurements describe the earlier body.** Among them are the [physics review](CEPHALOPOD_PHYSICS_REVIEW_2026_12.md) and the [hold experiments](../investigations/swimmer_hydrodynamics_2026_12/HOLD_PILOTS.md). Check out `5394b859` to repeat their numbers. It has the earlier bodies of both swimmers.
- **`build.py` needs SciPy.** It comes with the test extra: `python -m pip install -c constraints.txt -e ".[test]"`. The committed [`keuppia_levante_anatomical.xml`](../../environments/keuppia_levante/anatomical/assets/keuppia_levante_anatomical.xml) loads without it.

## What has not been trained

Nobody has trained a policy on this body, and nobody has shown that one can learn to hold, swim, steer or recover with it. A run of 5,120 steps only confirmed that training starts. A checkpoint of an equally short run on the earlier body was refused.

## Reproduction

Run these from the repository root, with the test and viz extras installed (`python -m pip install -c constraints.txt -e ".[test,viz]"`). A checkout of `e9f6c797` runs `validate`, `validate_jet` and `swim_sensitivity` for the earlier body.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest environments/shared/tests/test_keuppia_proportions.py
python -m environments.keuppia_levante.anatomical.validate
python -m environments.keuppia_levante.anatomical.validate_jet
python -m environments.shared.motion.swim_sensitivity > /tmp/swim-sensitivity.csv
MUJOCO_GL=egl python -m environments.keuppia_levante.anatomical.render_review comparison anatomy views
```

The last command draws both figures and the comparison in the species README. `MUJOCO_GL=egl` lets it draw on a Linux machine without a display. The table of both bodies, the friction, joint angles, overlaps, drag, trim, constant command and bend of the arm were measured with scratch scripts that are not in the repository.

## Sources

Opened in full: Donovan and Fuchs 2016 ([doi](https://doi.org/10.17161/to.v0i0.5675)) · Fuchs 2020 ([doi](https://doi.org/10.17161/to.vi.14661)) · Fuchs, Hoffmann and Klug 2021 ([doi](https://doi.org/10.1186/s13358-021-00241-z)) · Woodward 1896 ([doi](https://doi.org/10.1144/GSL.JGS.1896.052.01-04.12)) · press text of the Palaeontological Association, March 2009 ([ScienceDaily](https://www.sciencedaily.com/releases/2009/03/090317111902.htm)) · Wang et al. 2026 ([doi](https://doi.org/10.1038/s42003-026-11173-0)) · Amor et al. 2014 ([doi](https://doi.org/10.1371/journal.pone.0098982)) · González-Gómez et al. 2018 ([doi](https://doi.org/10.7717/peerj.6015)) · Zheng et al. 2022 ([doi](https://doi.org/10.3897/zookeys.1121.86264)) · Hanke and Kelber 2020 ([doi](https://doi.org/10.3389/fphys.2019.01637)) · Soto et al. 2020 ([doi](https://doi.org/10.3389/fphys.2020.01112)) · Allen et al. 2014 ([doi](https://doi.org/10.1002/jmor.20221)) · Jiménez-Badillo et al. 2021 ([doi](https://doi.org/10.3897/zookeys.1012.55718)) · Tramacere et al. 2013 ([doi](https://doi.org/10.1371/journal.pone.0065074)) · Amodio et al. 2021 and its film ([doi](https://doi.org/10.1002/ece3.7328)) · Huffard 2006 ([doi](https://doi.org/10.1242/jeb.02435))

Second-hand: the original description by Fuchs, Bracchi and Weis 2009 ([doi](https://doi.org/10.1111/j.1475-4983.2008.00828.x)). Its text could not be opened. Only the abstract and a web copy of its figures 2 and 5 were seen. The mantle of 112 × 63 mm, the arms of about 202 mm, the 10 mm at their bases, the largest sucker of 5 mm and the remark on parallel rows are quoted from others.

Abstract only: Becker and Warren 2015 ([doi](https://doi.org/10.1121/1.4919308)). Two papers by Fuchs and others of 2016 were read as abstracts too, one on the locomotion of Mesozoic cephalopods ([doi](https://doi.org/10.1111/let.12155)) and one on the inner organs of small octopuses from Lebanon ([doi](https://doi.org/10.1007/s12542-015-0256-6)). No number here comes from these two.

Not opened: Kruta et al. 2016 on *Proteroctopus* ([doi](https://doi.org/10.1111/pala.12265)), Sutton et al. 2016 on the family tree of fossil and living cephalopods ([doi](https://doi.org/10.1111/cla.12131)) and Schultze et al. 2010 on a supposed *Palaeoctopus* ([doi](https://doi.org/10.1111/j.1475-4983.2010.00943.x)).
