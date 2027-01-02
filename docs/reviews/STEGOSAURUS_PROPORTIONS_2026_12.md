# Stegosaurus stenops after the scanned skeleton NHMUK PV R36730

**December 27, 2026 · MuJoCo 3.10.0 · reference model without a plant revision**

> The measurements here predate the [Stegosaurus training task](../../environments/stegosaurus_stenops/README.md).
> References to training availability below describe the repository at the time of this review.

The *Stegosaurus* model has a new body. It follows one mounted skeleton in London, known as Sophie, whose surface scan is free to use. From beak to tail tip it measures 5.70 m (5.79 m before). Its hip joints stand 1.48 m above the ground (1.49 m), its shoulder joints 0.84 m (0.95 m), and its highest plate ends at 2.38 m (2.73 m). It weighs 1,560 kg as before. When it stands, its hind feet carry 66% of the weight (80%). The scripted walk keeps its order of steps, its stride and its speed of 0.25 m/s. The model belongs to no training task, and nobody has trained a policy on it. Decision D-D89 in the [recipes plan](../BEHAVIOR_RECIPES_PLAN.md) records the change.

![First body above and present body below, each from the right and from the front at one scale. Blue lines outline the scanned skeleton with its replicas. A dashed line marks plate 14, which was never found, and dots mark the joint centers of the model](stegosaurus_stenops_2026_12/anatomy.webp)

The blue lines are the same in both rows: the mounted skeleton in the surface scan by Maidment, Brassey and Barrett 2015 ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [doi:10.1371/journal.pone.0138352](https://doi.org/10.1371/journal.pone.0138352)), taken apart and set in the pose of the present body. The scan includes the replicas named below, among them the head, the hands and tail vertebrae 4 to 19. Plate 14, drawn with a dashed line, follows another skeleton, USNM 4934 (Gilmore 1914). The first lines of [`bone_outlines.csv`](stegosaurus_stenops_2026_12/bone_outlines.csv) list all changes to the scan.

## What is known and what is not

The skeleton was found in 2003 near Shell, Wyoming, in the Morrison Formation (Upper Jurassic). It belongs to a young adult that was still growing slowly. Its sex is unknown. Its thigh bone is 0.868 m long. Larger skeletons of *Stegosaurus* are known. The thigh bone measures more than 1.0 m in DMNH 2818 (Maidment et al. 2015), 1.060 m in USNM 4934, the type specimen from which the species was named, and 1.348 m in YPM 1853, the largest one known (Brassey et al. 2015, supplement). That is more than 1.15 times, 1.22 times and 1.55 times the length in this animal.

- **Bones of this animal:** the skull with the lower jaw in about 50 loose bones, all vertebrae of neck and back, the ribs of the trunk and most ribs of the neck, the hips with the right hip blade, the upper parts of tail vertebrae 1 to 3, tail vertebrae 20 to 37 and 39 to 45, two chevrons (small bones under the tail), the right upper arm and forearm, both shoulder blades, the left coracoid (a bone of the shoulder), both thighs and shins, some foot bones, 18 plates and four tail spikes. The museum keeps the bones of the skull apart from the mounted skeleton (Spencer and Griffiths 2014; Higgs 2024). The palatines and the vomer, which are bones of the palate, and the predentary, the bone inside the lower beak, are missing. Lautenschlager et al. 2016 put the skull together on the computer from CT scans of its bones.
- **Replicas in the mount:** the head, the whole left foreleg, both hands, the left hip blade, the right coracoid, tail vertebrae 4 to 19 and the bodies of 1 to 3, plate 14, 34 of the 36 chevrons, several neck ribs and some toe bones. Tail vertebrae 4 to 19 were found, but they were too decayed to be saved. The head of the model follows the shape of the replica, enlarged by 3% to the length of the real skull.
- **Never found:** any bone of the hands, and the plate that is counted as number 14. The forefeet of the model follow the replica hand, the hand bones of two other skeletons, USNM 7401 and USNM 4937 (Gilmore 1914), and fossil footprints that are thought to be of stegosaurs.
- **Not preserved in this skeleton:** muscle, skin, color, and the horn on beak, hooves, plates and spikes. How deep the belly hung and how high the animal held its head and tail are choices.

The mounted skeleton cannot be copied as it stands. Its feet stand at heights that differ by up to 117 mm, its tail rises by 18 to 31° for show, and the upper ends of its shoulder blades stand 8 to 12 cm off the ribs. Some of its ribs look straightened, probably by crushing (Brassey et al. 2015, supplement). For the evidence the scan was therefore taken apart on the computer and set in a new pose. The legs were placed on level ground, the trunk was turned nose up by 5.5°, the neck was raised, the mouth was closed, and the tail was leveled. The bends of neck and tail to the side were taken out. The shoulder blades were turned inward by 8°, the lower ends of ribs 3 to 9 were bent inward, and the hind feet were turned outward by 20°. The plates and spikes were moved and turned to the places and directions given below. The hips, the replica of the head and the long bones of thigh, shin and upper arm were resized by up to 4.3%, toward the lengths printed for the real bones. The plates were resized by up to 4.8%, to their sizes on the photographs of Maidment et al. 2015. The bones of the left legs, without the hand, are mirror images of the right ones. The right hand, shoulder blade and coracoid are mirror images of the left ones.

## What was wrong

These features of the first body (commit `e9f6c797`) disagree with the skeleton, or with what this review chose where the bones do not decide.

**Whole bones served as distances between joints.** The centers of hip and knee lie inside the rounded ends of the thigh bone, so they are closer together than this bone is long. The same is true of the upper arm bone. The shin bone and the radius begin below the centers of knee and elbow, and the distances to the next centers are longer than these bones. The first body used the printed lengths of four bones instead of these distances.

| Distance | First body | Between the joint centers on the scan | Printed length of the bone |
| --- | ---: | ---: | --- |
| Hip to knee | 0.868 m | 0.767 m | Thigh bone 0.868 m |
| Knee to ankle | 0.498 m | 0.520 m | Shin bone 0.498 m |
| Shoulder to elbow | 0.450 m | 0.355 m | Upper arm bone 0.450 m |
| Elbow to wrist | 0.312 m | 0.3845 m | Radius 0.312 m |

With these legs the first body stood crouched behind, with a knee of 133° instead of 165°, and high in front. Its shoulder joints were 0.95 m above the ground. The foreleg of the skeleton reaches no higher than 0.91 m, even with a straight elbow.

The other differences:

- **Trunk too deep.** 5 cm ahead of the hip joints it was 1.27 m high. The evidence has 0.89 m and allows 0.82 to 0.96 m.
- **No shelf over the hips.** The hip blades spread to both sides. Half a meter ahead of the hip joints the living animal was about 1.32 m wide there (1.28 to 1.36). The first body was nowhere wider than 1.01 m.
- **Neck and tail too low.** The joint of the neck stood 0.96 m above the ground instead of 1.17 m, and 0.22 m too far forward. The middle of the tail, 1.24 m behind the hip joints, was at 1.30 m instead of 1.61 m.
- **Plates of other sizes in other places.** Plates 1 to 8 were 1.4 to 3.5 times as long as the bones and up to 2.9 times as high. Plates 1 to 12 stood 0.2 to 0.9 m too far back, and 14 to 19 stood 0.25 to 0.65 m too far forward. The highest one was built 0.785 m high, without the part hidden in the back. Table 4 of Maidment et al. 2015 prints this height for the bone. On their photograph only the longest slanting measure comes close to it (0.749 m). Set on its lower edge, the bone is 0.616 m high, and about 0.1 m of it was hidden in the back. The bar in this photograph is 5 cm long, half as long as its caption says. The blades of the first body were up to 87 mm thick. The bone of the highest plate is 17 mm thick near its base.
- **Spikes too steep.** They rose by 40 and 35° instead of 25 and 28°.
- **Weight too far back.** The center of mass lay 0.28 m ahead of the hip joints instead of 0.38 to 0.43 m. The head weighed 19 kg instead of about 6 kg, and each foreleg 25 kg instead of 36 to 41 kg.
- **Too much weight on the hind feet.** They carried 80% when the animal stood. The text of the example took "four fifths" from a computer model by Mallison (2014, table 1: 82% with plates and 79% without). That model shows a composite mount in Brussels with the plates of this animal, and its author calls the trunk undersized. For this skeleton Dempsey et al. 2025 publish the center of mass. With the feet right under the hip and shoulder joints, 61 to 70% follow from it.

Other features of the first body lay inside their ranges. Among them are the length, the height of the hip joints, the distance between the shoulder joints, the length of the head, the height of the beak, the width of the neck, the weight, the length of the front spikes, the width of the soles and the time for one stride.

## Evidence

"Measured" means read in a paper, or taken from the surface scan or a scaled photograph of the bones. "Estimated" means computed, drawn round the bones or taken from other animals. "Chosen" means that nothing settles the value. The ranges are what we can defend, unless the last column says that a paper gives them. Every number beside the name of a paper was read in that paper or in its supplement. The numbers of the life-size sculpture of this animal are in the file `stegosaurus_stenops/sculpt/adult.json` of the [skins repository](https://github.com/mesozoic-labs/mesozoic-skins), with their sources and our confidence in them.

All heights are above the ground, and all distances forward or back are counted from the hip joints.

| Feature of the living animal | Value | Range | Basis |
| --- | --- | --- | --- |
| Beak to tail tip, along the ground | 5.70 m | 5.5–6.0 m | Estimated from the scan in its new pose. The range is the length given by Maidment et al. 2015 |
| Hip joints, height | 1.48 m | 1.45–1.51 m | Estimated from thigh, shin and foot with a knee of 165°. In the mount 1.47 m |
| Shoulder joints, height | 0.842 m | 0.76–0.90 m | Estimated from the scan in its new pose. In the mount 0.72 to 0.76 m |
| Shoulder joints, forward | 1.34 m | 1.27–1.42 m | Estimated in the same way. Dempsey et al. 2025 have 1.28 m |
| Hip to knee, knee to ankle | 0.767 m, 0.520 m | 0.75–0.78 m, 0.515–0.537 m | Estimated on the scan, between joint centers fitted to the ends of the bones |
| Shoulder to elbow, elbow to wrist | 0.355 m, 0.3845 m | 0.345–0.365 m, 0.375–0.395 m | Estimated in the same way |
| Between the hip joints, between the shoulder joints | 0.518 m, 0.560 m | 0.50–0.54 m, 0.46–0.60 m | Estimated from the scan in its new pose |
| Knee, elbow, inside angle when standing | 165°, 135° | 160–172°, 110–145° | Estimated from the distances and heights of the joints |
| Ankles, wrists, height | 0.205 m, 0.175 m | 0.18–0.21 m, 0.155–0.18 m | Estimated from the mount, with a pad under each foot. Its hands are replicas |
| Back without plates, highest place | 1.895 m | 1.86–1.92 m | Estimated. The highest vertebra reaches 1.877 m |
| Belly, lowest place | 0.70 m | 0.62–0.80 m | Chosen. Some of the ribs look straightened, and how they curved in life is not known |
| Trunk 5 cm ahead of the hip joints, from belly to back | 0.887 m | 0.816–0.958 m | Chosen |
| Width over the front corners of the hip blades, 0.50 m forward | 1.32 m | 1.28–1.36 m | Estimated. The bones alone are 1.26 m wide |
| Width over the ribs, 0.95 m forward | 0.98 m | 0.94–1.02 m | Estimated |
| Tail 0.60 m back, width | 0.476 m | 0.419–0.533 m | Estimated from the flesh on the tails of living reptiles (Mallison 2011) |
| Middle of the tail 1.24 m back, height | 1.61 m | 1.50–1.72 m | Chosen. The tail is held level |
| Joint of the neck, forward and height | 1.455 m, 1.168 m | 1.40–1.51 m, 1.10–1.24 m | Estimated. Between the last neck vertebra and the first of the back |
| Head, length | 0.375 m | 0.37–0.39 m | Measured on the skull that Lautenschlager et al. 2016 put together on the computer from CT scans of its loose bones. Horn on the beak adds 6 to 12 mm |
| Beak, height | 1.09 m | 0.6–1.3 m | Chosen |
| Number of plates | 19 | 18 or 19 | 18 were found. The other one, number 14, is chosen |
| Plate 14: height × length | 0.580 × 0.600 m | 0.47–0.67 × 0.51–0.69 m | Chosen after another skeleton |
| Plate 13, the highest: height × length of the bone | 0.616 × 0.584 m | | Measured on a photograph with a scale bar. In the scan the plate is 5% larger |
| Tip of plate 13, height | 2.38 m | 2.30–2.45 m | Estimated, without horn |
| Lean of the plates to the outside | 5–15° | 0–25° | Chosen |
| Tail spikes, length of the bone, front and rear pair | 0.378 m, 0.348 m | 0.37–0.385 m, 0.34–0.356 m | Measured |
| Front spikes, rising and pointing outward | 25°, 57° | 20–30°, 50–72° | Estimated |
| Rear spikes, rising and pointing outward | 28°, 41° | 23–33°, 31–45° | Estimated |
| Sole of the hind foot, length × width | 0.330 × 0.297 m | 0.30–0.38 × 0.25–0.30 m | Estimated from the foot bones with pad and horn, and from footprints thought to be of stegosaurs |
| Sole of the forefoot, length × width | 0.195 × 0.290 m | 0.177–0.205 × 0.24–0.30 m | Estimated from the replica hand, the hands of USNM 7401 and USNM 4937, and footprints thought to be of stegosaurs |
| Volume without plates and spikes | 1.81 m³ | 1.6–2.05 m³ | Estimated from the outlines drawn round the bones |
| Weight | 1,680 kg | 1,560–2,120 kg | Estimated. Brassey et al. 2015 give 1,560 kg for this skeleton, with a 95% prediction interval of 1,082 to 2,256 kg. The two models of Dempsey et al. 2025 give 1,676 and 2,063 kg |
| Head, each hind leg, each foreleg | 6, 91 and 41 kg | 5–8, 53–109 and 36–41 kg | Estimated. How much a leg weighs depends on where it is cut from the trunk |
| Center of mass, forward and below the hip joints | 0.38 m, 0.23 m | 0.38–0.43 m, 0.13–0.25 m | Estimated. Dempsey et al. 2025 give 0.381 and 0.428 m forward, 0.134 and 0.178 m below |
| Share of the weight on the hind feet when standing | 67% | 61–70% | Estimated from the center of mass and the places of the feet. The range follows from the center of mass of Dempsey et al. 2025, which lies 30 to 39% of the way from the hip joints to the shoulder joints, with the feet right under these joints |
| Hands and feet turned outward when standing | 20° | 10–35° | Chosen after a trackway thought to be of a stegosaur (Castanera et al. 2024). The paper gives about 35° for it. On its map the feet point 25° outward on average |
| Walk: stride, time for it, speed | 1.15 m, 2.0 s, 0.575 m/s | 1.05–1.30 m, 1.8–2.6 s, 0.45–0.75 m/s | Estimated from footprints thought to be of stegosaurs, the reach of the foreleg and living heavy mammals |

The stride, the outlines of the soles and the direction of the feet rest partly on fossil footprints. These prints are thought to be of stegosaurs, and most of them are of the type *Deltapodus*. According to Guillaume et al. 2022, relatives of *Dacentrurus*, another stegosaur, most likely made such prints, but the available data cannot confirm it. No trackway is known that surely belongs to *Stegosaurus*.

The sources disagree on four points.

- **Shoulder height.** Dempsey et al. 2025 place the shoulder joints only 0.52 m below the hip joints. With hips at 1.48 m that would be 0.96 m, higher than this foreleg reaches. The model follows the scan.
- **Center of mass.** Maidment, Henderson and Barrett 2014 put it 4 to 20% of the way from hip to shoulder in two reconstructions that follow mainly another skeleton, USNM 4934. Dempsey et al. 2025 have 30 to 39% for this one.
- **Number of plates.** Maidment et al. 2015 see a gap above the front of the tail and infer a nineteenth plate. Galton 2020 fills it with plate 15, which was found 2 m away, and counts 18.
- **Direction of the plates.** Nine plates (1, 2, 3, 4, 7, 8, 9, 10 and 13) stand the other way round in the mounted skeleton than in the photographs of Maidment et al. 2015. The model follows the photographs. For plates 8, 9 and 10 this is a choice, see [Decisions](#decisions).

## What changed

Both bodies were measured with the same script.

| Model in the pose of its file | First body | Present body |
| --- | ---: | ---: |
| Beak to tail tip | 5.79 m | 5.70 m |
| Hip joints, height | 1.490 m | 1.480 m |
| Shoulder joints, height | 0.950 m | 0.842 m |
| Shoulder joints, forward from the hip joints | 1.420 m | 1.340 m |
| Between the hip joints | 0.600 m | 0.518 m |
| Between the shoulder joints | 0.510 m | 0.560 m |
| Knee, inside angle | 133° | 165° |
| Elbow, inside angle | 148° | 135° |
| Highest place of the back, without plates | 2.010 m | 1.895 m |
| Lowest place of the belly | 0.580 m | 0.693 m |
| Greatest width of the trunk | 1.010 m | 1.315 m |
| Trunk 5 cm ahead of the hip joints, width × height | 0.99 × 1.27 m | 1.02 × 0.89 m |
| Trunk over the ribs, 0.95 m forward, width × height | 0.94 × 1.16 m | 0.97 × 0.98 m |
| Tail 0.60 m behind the hip joints, width × height | 0.64 × 0.69 m | 0.48 × 0.60 m |
| Middle of the tail 1.24 m behind the hip joints, height | 1.30 m | 1.61 m |
| Joint of the neck, forward and height | 1.678 m, 0.956 m | 1.455 m, 1.168 m |
| Beak, height | 0.68 m | 1.09 m |
| Highest plate, tip above the ground | 2.73 m | 2.38 m |
| Highest plate with the part hidden in the back, height × length | 0.856 × 0.530 m | 0.616 × 0.585 m |
| Plates 1 to 19, greatest thickness of each | 16–87 mm | 10–33 mm |
| Front spikes, rising and pointing outward | 40°, 62° | 25°, 57° |
| Rear spikes, rising and pointing outward | 35°, 54° | 28°, 41° |
| Sole of the hind foot, length × width | 0.393 × 0.278 m | 0.330 × 0.297 m |
| Sole of the forefoot, length × width | 0.161 × 0.252 m | 0.195 × 0.290 m |
| Volume without plates and spikes | 2.06 m³ | 1.81 m³ |
| Weight | 1,560 kg | 1,560 kg |
| Center of mass, forward and below the hip joints | 0.282 m, 0.260 m | 0.384 m, 0.234 m |

The table shows the pose in which the file stores the model. In the simulation neck and tail sag by about 2° in each of the three joints that turn up and down. When the animal stands, its beak is then 5 cm lower and its tail tip 14 cm lower. In the first body this was 4 and 13 cm.

![Four cuts square to the body, seen from the front, at one scale: root of the tail, hips, front corners of the hip blades and ribs. The first body is orange, the present one blue, the scanned skeleton gray. Its bones at the root of the tail and its left hip blade are replicas](stegosaurus_stenops_2026_12/cuts.webp)

![Plates and spikes of both bodies without the body, from the right and from above, numbered from the head](stegosaurus_stenops_2026_12/plates.webp)

Two more plates of pictures show both bodies [from six sides](stegosaurus_stenops_2026_12/matched_standing.webp) and [in detail](stegosaurus_stenops_2026_12/matched_details.webp): head, shoulder, hips, highest plate, spikes and feet.

The shapes now stand in tables beside the code. [`cross_sections.csv`](../../environments/stegosaurus_stenops/anatomical/assets/cross_sections.csv) holds 42 cuts through tail, trunk and neck, [`plate_outlines.csv`](../../environments/stegosaurus_stenops/anatomical/assets/plate_outlines.csv) the outline and thickness of each plate, and [`sole_outlines.csv`](../../environments/stegosaurus_stenops/anatomical/assets/sole_outlines.csv) the soles. The first lines of each file name the paper behind it and its license, and say what was changed. The cuts are estimates drawn round the bones of the scan. The plates show the bones as they are today, with their gaps and rebuilt parts, except for plate 14. With these finer shapes [`stegosaurus_stenops_anatomical.xml`](../../environments/stegosaurus_stenops/anatomical/assets/stegosaurus_stenops_anatomical.xml) grew from 0.43 to 1.28 MB and `limb_skins.xml` from 0.35 to 0.62 MB.

[`test_stegosaurus_proportions.py`](../../environments/shared/tests/test_stegosaurus_proportions.py) measures the finished model. It holds the main proportions to the ranges of the evidence, and it holds the model close to the values chosen here. [`test_stegosaurus_reference.py`](../../environments/shared/tests/test_stegosaurus_reference.py) repeats the walk of 60 seconds and compares every number with the record, [`validation.json`](../../environments/stegosaurus_stenops/anatomical/assets/validation.json).

## Decisions

- **The weight stays at 1,560 kg.** This is the weight that Brassey et al. 2015 estimate for this skeleton. The evidence prefers 1,680 kg, and 1,560 kg is the lowest value that it can defend.
- **Hands and feet point straight ahead,** and the legs bend in upright planes. The evidence turns them about 20° outward and sets the knee 41 mm farther out than the hip joint. The joints and the walk of the model were made for straight legs, and the direction of the feet is no question of size.
- **Nineteen plates.** Plate 14 has the outline of plate 14 of the type specimen USNM 4934 (Gilmore 1914), scaled to a height of 0.580 m and a length of 0.600 m, and the thickness of the replica in the mount. For a model with 18 plates it is not enough to leave it out. The evidence then also moves plates 11, 12 and 13 back by 0.10, 0.17 and 0.28 m and plate 15 forward by 0.11 m, and plates 15 to 19 change sides. This arrangement was not tested for contact between the plates.
- **Even plates stand on the left, odd ones on the right,** as in the mounted skeleton. The first body had them the other way round. The bones do not settle it, and the mirror image would be as well supported.
- **The front ends of the plates follow the photographs.** For plates 8, 9 and 10 this is a choice, because the bones do not settle which end was the front.
- **Plates 8 and 9 lean 15° outward** instead of the 13 and 14° of the evidence, so that they pass each other when the neck bends.
- **More muscle at the corners of the hip blades.** A skin close round the bones shows a sharp corner with a hollow on either side. The model fills these hollows with up to 47 mm of flesh, and with up to 14 mm at the upper edge of the shoulder blades. How much muscle lay there is chosen. The greatest width stays that of the evidence.
- **Horn is drawn on the beak and the hooves only.** How far it reached on the beak is chosen. Plates and spikes show the bare bones. In life, horn probably covered them and made them larger, but nobody knows by how much. Their weight in the model counts a layer of horn whose thickness is chosen.
- **Neck and tail keep their range.** The one joint of the neck turns by 16.6° to each side, and the four joints of the tail turn by 12° each. The evidence chooses 78° for the whole neck and 139.5° for the whole tail. In the walk the neck bends by up to 2° to a side and a joint of the tail by up to 4.5°.
- **The stops of elbow and knee follow *Kentrosaurus*** (Mallison 2010): 60 to 170° for the elbow and 60° for the bent knee. Its knee straightens to 180°. The model stops at 175°, so that the knee does not lock.
- **Neck and tail are held by springs that follow one rule.** The weight that a joint carries bends it down by 2.3°. Sideways it is a quarter as stiff. Both numbers and the damping are chosen, because no evidence sets them.

## Weights

Every part of the model weighs its volume times the density that Dempsey et al. 2025 used for this skeleton: 850 kg/m³ for the trunk, 800 for the neck, 1,000 for head, tail and legs, and 2,000 for plates and spikes. The sum is 1,675 kg. One common factor of 0.9312 brings it to 1,560 kg. The last column holds the published parts of their lighter model (1,676 kg), multiplied by 0.931 for the same total.

| Part | First body | Present body | Dempsey et al. 2025, for 1,560 kg |
| --- | ---: | ---: | ---: |
| Head | 19 kg | 5.8 kg | 6 kg |
| Neck without head | 29 kg | 83.9 kg | 47 kg |
| Trunk | 1,123 kg | 1,016.5 kg | 981 kg |
| Tail | 185 kg | 191.1 kg | 232 kg |
| Each upper arm, forearm, hand | 16, 6, 3 kg | 23.0, 10.5, 6.8 kg | 21, 10, 6 kg |
| Each thigh, shank, foot | 54, 17, 6 kg | 62.0, 18.2, 10.9 kg | 84, 22, 4 kg |

Some parts differ because they are cut in other places. The neck of the model begins at its joint between the last neck vertebra and the first of the back, so it carries flesh of the shoulders. Its tail begins 0.49 m behind the hip joints, the published one at the hips. The published thigh has all its muscle up to the hip blade. The foot of the model includes a thick pad.

Plates and spikes weigh 63 kg together. This counts a layer of horn that is not drawn. For this skeleton Brassey et al. 2015 give 34 kg for the bone of the plates alone, without the spikes. The lighter model of Dempsey et al. 2025 holds 97 kg of plates and spikes in 1,676 kg, which is 90 kg at 1,560 kg.

## The walk

`WalkController` still moves the feet in the same order, with the same stride of 0.46 m in 1.85 s, and the limits of the motors are the same. Five settings changed.

| Setting | First body | Present body | Why |
| --- | ---: | ---: | --- |
| Trunk sinks before the first step | 1.5 cm | 6 cm | The hind legs stand almost straight. With 1.5 cm two feet alone carried the animal in 9 to 16% of seconds 1 to 4, and the left elbow ran 1.4 to 1.6° past its stop. With 4 cm the right knee still ran 1.5 to 1.7° past its stop, just before this foot left the ground for the first time |
| Place of the trunk before the first step, and after the next ones | 0, then 6 cm forward | 5 cm back, then 0 | At rest the wrists stand 15 cm behind the shoulder joints. With the first values the right knee ran 1.6 to 1.7° past its stop, and a start rolled by 2° to one side brought a shoulder motor to its limit |
| Swing of the trunk to each side | 10 cm | 9 cm | With 10 cm two feet alone carried the animal for moments during the first steps |
| Stiffness and damping of the leg motors | 100% | 171 to 180% | The legs are heavier. With the first values two feet alone carried the animal in 2.6 to 2.8% of seconds 4 to 14, because the hind feet landed up to 45 ms late |
| Rise of the trunk after a stop | at once | within 1 s | Lifted at once, the animal fell after 7 of 111 stops |

The reasons in the last column come from runs on the present body in which only this setting was changed, to the value of the first body or to the one named there. For the last row these are the 111 stops described under [Limits](#limits). For the others they are walks of 14 s, one from a level start and two from starts rolled by 2° to either side. A foot counts there as carrying the animal when it bears more than 1% of the weight.

Both bodies pass all 21 checks of `validate.py`. These are the records of a walk of 60 s, measured from second 4 to the end.

| Trial | First body | Present body |
| --- | ---: | ---: |
| Way and speed | 13.94 m, 0.249 m/s | 13.92 m, 0.249 m/s |
| Weight on the hind feet, standing | 80.5% | 65.8% |
| Weight on the hind feet, walking | 78.2% | 68.2% |
| Center of mass, standing: distance inside the edge of the area between the feet | 36.3 cm | 34.3 cm |
| The same at the worst moment of the walk | 8.8 cm outside | 0.2 cm inside |
| Highest demand on a motor, share of its limit, from the start and after second 4 | 97%, 81% | 79%, 70% |
| Slip of a loaded foot, 95th percentile | 1.46 cm/s | 1.11 cm/s |
| Lowest swing of a foot above the ground | 7.2 cm | 7.2 cm |
| Share of the stride that a foot is on the ground | 75.8–77.8% | 76.8–78.4% |
| Trunk moves up and down, and from side to side | 0.6 cm, 22.3 cm | 0.7 cm, 19.7 cm |

From second 4 on, the present body carries its center of mass inside the area between the feet on the ground at every sample. This area is drawn round all points where a foot presses on the ground with more than 1 N. The first body carried its center of mass outside it in 47.8% of the samples. The present body loses this balance once at the start: during the first step of the right hind foot its center of mass lies up to 8 mm outside in the samples, for 0.04 s, with three feet on the ground. In the first body it lay almost 10 cm outside during the same step, when only two feet carried more than 1% of the weight. In this walk at least three feet of the present body always carry more than 1% each.

Walks of 24 s that began rolled by 2° to either side, and walks on floors with a friction coefficient of 0.65 and 0.85 instead of 1, passed the same 21 checks on both bodies. Walks of 14 s of the present body also passed with 5% more and 5% less weight, and with the center of mass moved 3 cm forward or back.

![The walk of the present body over two strides: weight on each foot, height of each foot above the ground, and distance of the center of mass from the edge of the area between the feet on the ground](../../environments/stegosaurus_stenops/anatomical/gait.png)

The shared [terrain example](../../environments/shared/motion/README.md) lets the model walk over a mound of 3.5 cm. There the present body tilts by at most 2.2° (3.8°) and loads the mound with up to 5,153 N (6,701 N). Each of its feet lands three times. The forefeet of the first body landed four and five times.

## Limits

- **A slow, short walk.** The living animal probably took strides of 1.15 m at 0.575 m/s. The model takes strides of 0.46 m at 0.25 m/s. They were chosen for a steady walk, and this change left them alone.
- **Straight feet.** Because knees and feet are not turned outward, some of the scanned leg bones would stand out of the drawn legs: 2.3% of the points of the thigh bone by up to 21 mm, 8.6% of the shin by up to 25 mm and 14.5% of the foot by up to 29 mm. Of the replica hand 11.5% would stand out by up to 26 mm. This has another reason: its fingers spread wider than the drawn hand.
- **Starting with a hind foot.** The walk begins with a forefoot. In six trials that began with a hind foot, a joint ran 2.6 to 2.9° past its stop, and one of the 21 checks failed each time. The first body failed one to seven checks in the same trials. No code of the example starts this way.
- **Stopping.** The walk was stopped 111 times, once every 0.1 s from second 1 to second 12. The animal never fell, but in 110 cases a motor of the legs reached its limit. Added up over one stop, this lasted 0.05 s in the median and 0.63 s at most. In the first body it happened in 104 cases and lasted 0.02 s in the median and 0.08 s at most. In one more trial, stopped at 2.35 s, a motor of the first body was at its limit for 0.60 s.
- **Narrow balance in the walk.** From second 4 on, the center of mass comes within 2 mm of the edge of the area between the feet on the ground. This area also counts a foot that carries less than 1% of the weight. Without such feet it is smaller, and the center of mass lies up to 1 mm outside it in 0.5% of the samples. During the first step of the right hind foot the center of mass lies up to 8 mm outside either area. In a body with its center of mass 3 cm farther back it lay up to 18 mm outside during this step and up to 8 mm later.
- **Other ground.** Slopes, turns and rough ground were not tried, apart from the one mound.
- **Hidden bodies.** The shapes that carry the weight of trunk, neck and tail are rows of ellipsoids. At the widest, highest and lowest point of each cut they stand up to 69 mm out of the drawn hide and lie up to 186 mm inside it. Elsewhere they stand up to 106 mm out, on the flanks below the front corners of the hip blades. Their weights come from the hide, so this does not change the balance. It would count if something touched the trunk, but only the feet touch the ground.
- **Two cuts at the front of the chest** (1.38 and 1.50 m forward) hang 8 mm lower than the outline round the bones, so that the skin has no edge there.
- **Gap between the jaws.** Ahead of the corner of the mouth the model has two jaws with a narrow gap between them. The cuts of the evidence run round both jaws in one curve there, so those of the model have 6 to 50% less area.
- **One stiff trunk.** The model has no joints in the back, between neck and head, in the jaw or at the shoulder blades.
- **Broken plates.** Plate 2 and all plates that were found from number 7 on are partly broken, crushed or rebuilt, and the model shows them as they are. The largest gaps are in 2, 13, 15, 16, 17 and 19. Plate 13 was probably shaped like 11 or 12.

## What this breaks

Nothing is refused. The model is not a registered species, no training task or checkpoint uses it, and it has no fingerprint. These things of the first body no longer fit:

- **Saved joint angles and states.** Zero is the standing pose of the file, and this pose is new. The same angle therefore means another place of the leg. A walk recorded with `WalkController` does not fit either.
- **Geom numbers.** One geom is new, `lower_beak`, and the order has changed. All other names are the same. Bodies, joints, sites, motors and skins keep names, number and order.
- **Mesh names.** `manual_nail` and `pedal_hoof` are gone. `lf_nail0`, `lf_nail1`, `rf_nail0`, `rf_nail1`, `lh_ungual0` to `lh_ungual2`, `rh_ungual0` to `rh_ungual2` and `lower_beak` are new.
- **Carriers.** Plates 4 to 8 now ride on the neck, plate 14 on `tail_1`, 15 and 16 on `tail_2`, 17 and 18 on `tail_3`, and 19 and the front spikes on `tail_4`.
- **Sides.** The odd plates were on the left and are now on the right.
- **Limits of elbow and knee.** They are the only joint limits that changed. In degrees from the standing pose they are −75.1 to 34.9 for the elbow (−85.9 to 28.6 before) and −10.4 to 104.6 for the knee (−28.6 to 91.7).
- **Code.** `limbs.morphology()` returns five values instead of four. The new one is the fourth: how far the wrist or ankle lies ahead of the upper joint at rest. The direction of the bend is now the fifth. `axial.add_axial()` takes the parts and springs of `masses.py` instead of the actuators, and `limbs.add_limbs()` takes the parts as a fourth argument. `cross_sections.csv` replaces the tables `TRUNK`, `NECK` and `TAIL` of `axial.py`.

## What has not been trained

Nobody has trained a policy on this body, and the repository has no training task for *Stegosaurus*. The walk is a script. It shows that this body can stand and walk on level ground within the limits of its motors. It does not show that a policy can learn to.

## Reproduction

Run these from the repository root, with the test and viz extras installed (`python -m pip install -c constraints.txt -e ".[test,viz]"`). A checkout of `e9f6c797` runs the three `validate` commands for the first body.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest environments/shared/tests/test_stegosaurus_proportions.py environments/shared/tests/test_stegosaurus_reference.py
python -m environments.stegosaurus_stenops.anatomical.validate --walk-seconds 60
python -m environments.stegosaurus_stenops.anatomical.validate --walk-seconds 24 --roll-deg 2
python -m environments.stegosaurus_stenops.anatomical.validate --walk-seconds 24 --roll-deg -2
MUJOCO_GL=egl python -m environments.stegosaurus_stenops.anatomical.render_review anatomy cuts plates standing details gait
```

The last command draws every figure of this page. It takes the first body from commit `e9f6c797`, which a shallow clone has to fetch first. `MUJOCO_GL=egl` lets it draw on a Linux machine without a display. On a machine without a graphics card it uses up to 5.9 GB of memory. The numbers of both bodies that these commands do not print were measured with scratch scripts that are not in the repository. Among them are the table of both bodies, the weights of the parts, the added muscle, the sag and the bends of neck and tail, the trials with other settings, friction, weight and starts, the stops, the mound, the bones outside the skin, and the comparisons with the hidden bodies, the jaws and the chest.

## Sources

Opened in full and used here: Maidment, Brassey and Barrett 2015, the bones and the surface scan ([doi](https://doi.org/10.1371/journal.pone.0138352)) · Brassey, Maidment and Barrett 2015, the weight ([doi](https://doi.org/10.1098/rsbl.2014.0984)) · Dempsey et al. 2025, weights of the parts, densities and center of mass ([doi](https://doi.org/10.1111/brv.70026)) · Lautenschlager et al. 2016, the skull ([doi](https://doi.org/10.1038/srep26495)) · Gilmore 1914, the type specimen and other skeletons ([doi](https://doi.org/10.5962/bhl.title.63658)) · Mallison 2010, 2011 and 2014, posture and tail of *Kentrosaurus* and the center of mass of stegosaurs ([doi](https://doi.org/10.1007/s00015-010-0024-2), Palaeontologia Electronica 14(2) 10A, [doi](https://doi.org/10.5194/fr-17-33-2014)) · Maidment, Henderson and Barrett 2014, center of mass ([doi](https://doi.org/10.1007/s00114-014-1239-2)) · Senter 2010, the hand ([doi](https://doi.org/10.4202/app.2009.1105)) · Galton 2020, the plates ([doi](https://doi.org/10.5281/zenodo.4460690)) · Carpenter 1998, armor and tail (Modern Geology 23:127–144) · Mateus et al. 2011, Guillaume et al. 2022, Castanera et al. 2024 and dePolo et al. 2020, footprints thought to be of stegosaurs ([doi](https://doi.org/10.4202/app.2009.0055), [doi](https://doi.org/10.21695/cterraesj.v20i1.437), [doi](https://doi.org/10.1038/s41598-024-64298-9), [doi](https://doi.org/10.1371/journal.pone.0229640)) · Hutchinson et al. 2006, walking elephants ([doi](https://doi.org/10.1242/jeb.02443))

Press articles: Spencer and Griffiths 2014 ([IOL](https://iol.co.za/news/2014-12-04-dinosaur-fossil-inspires-genuine-wonder/)) and Higgs 2024 ([IFLScience](https://www.iflscience.com/are-dinosaur-skeletons-in-museums-the-real-thing-75146)), the replica of the head and the loose bones of the skull

Abstract or press text only: Hayashi et al. 2012, growth of plates and spikes ([doi](https://doi.org/10.1111/j.1475-4983.2011.01122.x)) · Main et al. 2005, plates. No number here comes from these two.

Not opened, among others: Siber and Möckli 2009, a book with the finders' map and first photographs of this skeleton · Brassey et al. 2017, the hind leg muscles of this skeleton (Journal of Vertebrate Paleontology 37:e1361432) · Redelstorff and Sander 2009, the bone tissue of this skeleton · Carpenter et al. 2005 and McWhinney et al. 2001, the tail spikes · Galton and Upchurch 2004, a chapter on stegosaurs · Buffrénil et al. 1986, Farlow et al. 1976 and Hayashi et al. 2009, plates · Fujiwara 2009, the elbow. What they say is known here only through the papers above.
