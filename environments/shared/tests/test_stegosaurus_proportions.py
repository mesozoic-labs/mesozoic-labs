"""The Stegosaurus example keeps the proportions of the skeleton that it shows, NHMUK PV R36730.

Meters, kilograms and degrees. x points forward from the hip joints, y to the left and z up from the ground. Each
proportion has its best value and the lowest and highest one that the evidence allows. The size of plates and spikes is
measured on the bones. The distances between two joints of a leg are estimates: the centers of the joints were fitted to
the ends of the bones in the scan. The standing pose, the flesh and the places that depend on them are estimates too.
How high the head and the tail are held, how deep the belly hangs, how much muscle softens the corners of the hip blades
and the upper edges of the shoulder blades, on which side and how far outward each plate leans, and what shows of the
eyes: all this is chosen. Plates and spikes are drawn without their horn.

Sources:

- Bones, surface scan of the mounted skeleton, and all places taken from it: Maidment, Brassey and Barrett 2015,
  doi:10.1371/journal.pone.0138352. Parts of the mount are replicas, among them the head, the left foreleg, both hands,
  the left hip blade and tail vertebrae 4 to 19. Each cut through trunk, neck, tail and legs is drawn round the bones of
  the mount, and so are the soles. At hips and shoulders the cuts of the model have more muscle than the outlines close
  round the bones. The outlines of plates and spikes come from the photographs of the same paper.
- Plate 14, which was never found: that of the skeleton USNM 4934 in Gilmore 1914, doi:10.5962/bhl.title.63658.
- Flesh of the tail: Mallison 2011, Palaeontologia Electronica 14 (2) 10A, for the relative Kentrosaurus.
- Head: Lautenschlager et al. 2016, doi:10.1038/srep26495. They put the skull together on the computer from CT scans of
  its loose bones, and the head of the model has its length. The shape follows the replica in the mount.
- Soles and hooves: footprints that are thought to be of stegosaurs, in Mateus et al. 2011, doi:10.4202/app.2009.0055,
  Guillaume et al. 2022, doi:10.21695/cterraesj.v20i1.437, and Castanera et al. 2024, doi:10.1038/s41598-024-64298-9.
  No hand bone of this animal was found. The bones in its fore hooves are taken half way in size between those of two
  skeletons in Gilmore 1914, the young USNM 7401 and the large USNM 4937.
- Stops of elbow and knee: Kentrosaurus in Mallison 2010, doi:10.1007/s00015-010-0024-2. The knee stops at 175 instead
  of 180 degrees so that it does not lock.
- Weight: Brassey, Maidment and Barrett 2015, doi:10.1098/rsbl.2014.0984.
- Densities, center of mass and the two heavier weights: Dempsey et al. 2025, doi:10.1111/brv.70026. The load on the
  hind feet is computed from this center of mass, with the feet right under the hip and shoulder joints.
"""

from itertools import combinations, product
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest

from environments.shared.surface_bounds import edge_crossings, mesh_points, skin_bounds, transverse_section
from environments.stegosaurus_stenops.anatomical.build import MODEL_PATH
from environments.stegosaurus_stenops.anatomical.validate import FEET, summarize, trial
from environments.stegosaurus_stenops.anatomical.walk import PERIOD, START, WalkController

#: Best value, lowest, highest, and how close the model comes to the best value.
PROPORTIONS = {
    # The skeleton as it stands.
    "hip joints above the ground": (1.48, 1.45, 1.51, 0.001),
    "shoulder joints above the ground": (0.842, 0.76, 0.90, 0.001),
    "shoulder joints ahead of the hip joints": (1.34, 1.27, 1.42, 0.001),
    "between the hip joints": (0.518, 0.50, 0.54, 0.001),
    "between the shoulder joints": (0.56, 0.46, 0.60, 0.001),
    "hip joint to knee joint": (0.767, 0.75, 0.78, 0.001),
    "knee joint to ankle joint": (0.520, 0.515, 0.537, 0.001),
    "shoulder joint to elbow joint": (0.355, 0.345, 0.365, 0.001),
    "elbow joint to wrist joint": (0.3845, 0.375, 0.395, 0.001),
    "ankle joints above the ground": (0.205, 0.18, 0.21, 0.001),
    "wrist joints above the ground": (0.175, 0.155, 0.18, 0.001),
    "inside angle of the knee": (165, 160, 172, 1),
    "inside angle of the elbow": (135, 110, 145, 1),
    "knee ahead of the hip joint": (0.051, 0, 0.10, 0.01),
    "elbow behind the shoulder joint": (0.207, 0.16, 0.25, 0.01),
    # The legs of the model bend in upright planes. Those of the skeleton stand a little askew.
    "ankles beside the midline": (0.285, 0.21, 0.29, 0.03),
    "wrists beside the midline": (0.27, 0.25, 0.31, 0.02),
    # The outline.
    "beak to tail tip": (5.70, 5.5, 6.0, 0.001),
    "beak ahead of the hip joints": (2.815, 2.70, 2.85, 0.001),
    "beak above the ground": (1.085, 0.6, 1.3, 0.001),
    "tail tip behind the hip joints": (2.885, 2.80, 2.95, 0.001),
    "tail tip above the ground": (1.529, 1.3, 1.9, 0.001),
    "middle of the tail 1.24 m behind the hip joints": (1.613, 1.50, 1.72, 0.01),
    "top of the back": (1.895, 1.86, 1.92, 0.01),
    "lowest place of the belly": (0.696, 0.62, 0.80, 0.01),
    "greatest width, over the front corners of the hip blades": (1.322, 1.28, 1.36, 0.01),
    "greatest width ahead of the hip joints": (0.50, 0.45, 0.55, 0.03),
    "width of the head": (0.184, 0.176, 0.196, 0.005),
    "highest plate above the ground": (2.38, 2.30, 2.45, 0.01),
    # The weight that Brassey et al. estimate for this skeleton is the lowest of the range. The two bodies of Dempsey et
    # al. have their center of mass 0.381 and 0.428 ahead of the hip joints and 0.134 and 0.178 below them. The flesh
    # close round the bones gives the values here with the densities of that paper. The muscle added to it moves them by
    # about 1 mm.
    "weight": (1560, 1560, 2120, 0.01),
    "each hind limb": (91, 53, 109, 1),
    "each forelimb": (41, 36, 41, 1),
    "head": (6, 5, 8, 1),
    "center of mass ahead of the hip joints": (0.383, 0.38, 0.43, 0.005),
    "center of mass below the hip joints": (0.234, 0.13, 0.25, 0.005),
}
#: Cuts through tail, trunk and neck at x: lowest and highest point, greatest width, area in square meters. Where muscle
#: was added, width and area are the model's own choice. OUTLINES below has these cuts without it.
CUTS = {
    -2.83: (1.507, 1.549, 0.040, 0.0013),
    -2.60: (1.474, 1.594, 0.072, 0.0071),
    -2.40: (1.456, 1.640, 0.096, 0.0145),
    -2.20: (1.441, 1.688, 0.116, 0.0239),
    -2.00: (1.428, 1.734, 0.136, 0.0347),
    -1.80: (1.413, 1.772, 0.164, 0.0496),
    -1.60: (1.405, 1.796, 0.196, 0.0635),
    -1.40: (1.396, 1.812, 0.230, 0.0769),
    -1.20: (1.386, 1.836, 0.270, 0.0937),
    -1.00: (1.368, 1.860, 0.318, 0.1196),
    -0.80: (1.338, 1.886, 0.382, 0.1575),
    -0.60: (1.288, 1.892, 0.476, 0.2130),
    -0.45: (1.215, 1.888, 0.600, 0.2787),
    -0.32: (1.115, 1.892, 0.830, 0.4413),
    -0.20: (1.055, 1.895, 1.004, 0.5706),
    -0.08: (1.010, 1.890, 1.064, 0.6710),
    0.05: (0.965, 1.852, 1.024, 0.6945),
    # From here to 0.66 body wall and thigh muscles fill the hollow flank behind and ahead of the front corner of the
    # hip blade, so that the corner is blunt. The cuts at 0.465, 0.535 and 0.62 were added to bend the skin evenly.
    0.20: (0.905, 1.828, 1.027, 0.7493),
    0.32: (0.862, 1.814, 1.148, 0.8488),
    0.42: (0.832, 1.807, 1.283, 0.9296),
    0.465: (0.820, 1.803, 1.315, 0.9451),
    0.50: (0.812, 1.799, 1.318, 0.9446),
    0.535: (0.804, 1.795, 1.284, 0.9347),
    0.57: (0.796, 1.791, 1.229, 0.9167),
    0.62: (0.786, 1.784, 1.131, 0.8852),
    0.66: (0.778, 1.777, 1.064, 0.8627),
    0.80: (0.752, 1.744, 1.016, 0.7915),
    # From here to 1.18 a little muscle softens the upper edge of the shoulder blade. The greatest widths stay.
    0.95: (0.728, 1.706, 0.976, 0.7549),
    1.02: (0.719, 1.678, 0.956, 0.7356),
    1.10: (0.708, 1.646, 0.932, 0.7173),
    1.18: (0.702, 1.605, 0.898, 0.6693),
    1.25: (0.696, 1.570, 0.868, 0.6137),
    1.38: (0.700, 1.480, 0.772, 0.4938),
    1.50: (0.730, 1.392, 0.620, 0.3344),
    1.60: (0.786, 1.306, 0.484, 0.1970),
    1.72: (0.840, 1.232, 0.380, 0.1178),
    1.86: (0.884, 1.200, 0.316, 0.0790),
    2.00: (0.928, 1.218, 0.270, 0.0619),
    2.15: (0.984, 1.262, 0.236, 0.0519),
    2.30: (1.050, 1.306, 0.212, 0.0429),
    2.42: (1.092, 1.338, 0.196, 0.0381),
}
#: Half widths of some of these cuts at shares of their height, from the belly to the back. They show the shelf of the
#: hip blades under a back shaped like a roof, the narrower flank below it, and the upper edge of the shoulder blades.
#: The cuts from 0.20 to 1.18 are all those with added muscle. Their widths are the model's own choice.
SHARES = (0.1, 0.25, 0.5, 0.7, 0.8, 0.9)
SHAPES = {
    -0.20: (0.2890, 0.4057, 0.5025, 0.3675, 0.2533, 0.1394),
    0.20: (0.3719, 0.4448, 0.5006, 0.5019, 0.4215, 0.2477),
    0.32: (0.3942, 0.4703, 0.5417, 0.5728, 0.5078, 0.2805),
    0.42: (0.4023, 0.4799, 0.5757, 0.6411, 0.5779, 0.3017),
    0.465: (0.3991, 0.4791, 0.5777, 0.6577, 0.5914, 0.3069),
    0.50: (0.3966, 0.4791, 0.5738, 0.6589, 0.5871, 0.3110),
    0.535: (0.3957, 0.4818, 0.5660, 0.6420, 0.5601, 0.3040),
    0.57: (0.3948, 0.4863, 0.5564, 0.6117, 0.5118, 0.2970),
    0.62: (0.3909, 0.4883, 0.5388, 0.5556, 0.4489, 0.2977),
    0.66: (0.3877, 0.4899, 0.5266, 0.5116, 0.4141, 0.2982),
    0.95: (0.3308, 0.4537, 0.4826, 0.4325, 0.3746, 0.2676),
    1.02: (0.3225, 0.4430, 0.4733, 0.4331, 0.4050, 0.2639),
    1.10: (0.3128, 0.4311, 0.4612, 0.4253, 0.4132, 0.3428),
    1.18: (0.2986, 0.4127, 0.4459, 0.4064, 0.3890, 0.3455),
    1.25: (0.2853, 0.3962, 0.4318, 0.3897, 0.3506, 0.3076),
}
#: The trunk without added muscle: outlines drawn close round the bones at x, as half widths in millimeters at LEVELS of
#: the height. The heights are those of CUTS, and between two of these cuts each outline changes evenly.
LEVELS = np.r_[0, 0.01, np.arange(1, 40) / 40, 0.99, 1]
OUTLINES = {
    -0.45: (0, 70, 113, 152, 176, 197, 215, 230, 242, 254, 263, 272, 280, 286, 291, 294, 297, 299, 300, 297, 293, 287,
            280, 272, 263, 253, 241, 230, 217, 203, 189, 174, 160, 146, 132, 117, 102, 88, 72, 54, 31, 14, 0),
    -0.32: (0, 96, 150, 195, 225, 250, 270, 287, 303, 318, 332, 345, 358, 369, 379, 389, 398, 403, 408, 411, 413, 415,
            411, 404, 391, 377, 360, 340, 320, 298, 277, 255, 233, 211, 189, 167, 144, 122, 99, 73, 40, 17, 0),
    -0.20: (0, 129, 174, 224, 260, 289, 314, 337, 356, 374, 390, 406, 420, 433, 446, 457, 468, 477, 486, 492, 498, 502,
            501, 496, 488, 472, 452, 426, 397, 368, 338, 310, 281, 253, 225, 196, 167, 139, 111, 80, 43, 18, 0),
    -0.08: (0, 154, 230, 296, 338, 367, 390, 407, 421, 433, 444, 454, 464, 473, 482, 490, 498, 505, 512, 519, 525, 531,
            532, 531, 529, 522, 509, 488, 458, 425, 388, 356, 324, 291, 256, 222, 188, 156, 122, 86, 45, 19, 0),
    0.05: (0, 125, 198, 271, 317, 352, 376, 395, 410, 424, 435, 445, 454, 462, 469, 476, 483, 489, 494, 500, 505, 509,
           511, 512, 512, 512, 511, 507, 497, 483, 466, 439, 408, 373, 332, 291, 248, 205, 164, 120, 67, 29, 0),
    0.20: (0, 166, 237, 303, 343, 372, 392, 408, 420, 429, 437, 443, 448, 452, 455, 458, 460, 462, 464, 466, 469, 471,
           473, 476, 478, 478, 477, 476, 474, 470, 462, 449, 432, 408, 377, 339, 295, 248, 198, 151, 92, 44, 0),
    0.32: (0, 170, 246, 322, 365, 394, 415, 432, 445, 455, 463, 468, 474, 478, 481, 485, 488, 491, 495, 499, 504, 510,
           516, 526, 536, 546, 555, 563, 567, 568, 558, 543, 521, 491, 448, 393, 336, 280, 226, 170, 105, 50, 21),
    0.42: (0, 164, 256, 330, 372, 402, 425, 440, 452, 462, 469, 476, 480, 485, 489, 494, 498, 504, 512, 521, 532, 545,
           560, 578, 597, 614, 629, 638, 644, 642, 635, 615, 582, 540, 488, 425, 362, 302, 244, 185, 117, 60, 22),
    0.50: (0, 151, 243, 321, 364, 397, 418, 435, 450, 461, 470, 477, 483, 488, 493, 497, 502, 507, 514, 521, 532, 544,
           558, 576, 594, 615, 632, 646, 656, 660, 657, 645, 624, 587, 527, 453, 379, 311, 250, 191, 126, 70, 23),
    0.57: (0, 165, 249, 321, 364, 395, 418, 438, 454, 468, 478, 486, 493, 499, 503, 507, 511, 516, 523, 531, 540, 549,
           559, 568, 575, 581, 584, 582, 574, 562, 546, 521, 493, 462, 425, 386, 343, 297, 247, 192, 128, 71, 0),
    0.66: (0, 153, 237, 310, 354, 388, 414, 436, 454, 469, 481, 490, 497, 503, 508, 512, 515, 518, 520, 521, 522, 523,
           522, 520, 516, 511, 504, 496, 485, 472, 459, 443, 425, 406, 383, 359, 330, 298, 261, 217, 156, 97, 0),
    0.80: (0, 119, 183, 253, 302, 341, 372, 399, 421, 440, 456, 469, 481, 490, 496, 502, 505, 507, 508, 507, 505, 503,
           499, 494, 488, 481, 473, 463, 453, 441, 428, 413, 396, 378, 357, 334, 308, 278, 242, 199, 139, 87, 0),
    0.95: (0, 115, 178, 246, 293, 331, 361, 387, 408, 426, 441, 454, 464, 472, 479, 484, 486, 488, 488, 487, 485, 482,
           478, 473, 468, 461, 453, 444, 434, 423, 410, 396, 380, 363, 343, 321, 296, 268, 234, 192, 135, 85, 0),
    1.02: (4, 112, 174, 240, 286, 322, 352, 377, 398, 416, 431, 443, 453, 462, 468, 472, 476, 477, 477, 476, 475, 472,
           468, 464, 458, 452, 444, 436, 428, 420, 414, 411, 408, 402, 380, 336, 296, 264, 230, 189, 134, 86, 19),
    1.10: (0, 103, 168, 232, 277, 313, 342, 366, 387, 405, 419, 431, 442, 450, 456, 461, 463, 465, 466, 465, 463, 461,
           458, 453, 448, 442, 435, 427, 419, 414, 410, 410, 410, 409, 405, 395, 377, 343, 267, 192, 133, 94, 19),
    1.18: (5, 100, 161, 222, 265, 299, 326, 350, 370, 387, 401, 413, 423, 431, 437, 442, 445, 448, 448, 448, 447, 445,
           443, 439, 435, 430, 423, 416, 408, 402, 397, 393, 391, 389, 384, 376, 363, 344, 297, 243, 166, 103, 19),
    1.25: (0, 110, 158, 212, 253, 285, 312, 335, 354, 371, 384, 396, 406, 414, 421, 426, 430, 432, 434, 434, 433, 432,
           430, 427, 423, 418, 413, 406, 398, 390, 380, 371, 362, 351, 341, 333, 324, 308, 261, 191, 136, 91, 18),
    1.38: (0, 232, 266, 281, 295, 302, 309, 316, 322, 330, 340, 350, 359, 367, 373, 378, 382, 384, 385, 386, 385, 384,
           382, 379, 376, 372, 368, 362, 355, 344, 334, 323, 311, 297, 281, 264, 244, 221, 193, 159, 113, 74, 16),
}  # fmt: skip
#: The drawn parts of the head, and cuts through all of them at x: lowest and highest point, greatest width, area in
#: square meters. From 2.62, the corner of the mouth, the area is that of both jaws with the free mouth between them,
#: out of the two tables of the evidence. These end before 2.815, so the last area is that of the drawn horn.
HEAD_PARTS = ("axial_hide", "upper_beak", "dentary", "lower_beak")
HEAD = {
    2.50: (1.085, 1.312, 0.184, 0.0374),
    2.56: (1.086, 1.277, 0.174, 0.0297),
    2.62: (1.086, 1.248, 0.148, 0.0186),
    2.68: (1.077, 1.207, 0.112, 0.0117),
    2.74: (1.061, 1.176, 0.092, 0.0081),
    2.79: (1.056, 1.128, 0.068, 0.0030),
    2.815: (1.074, 1.092, 0.024, 0.0002),
}
#: Width of the lower jaw at x.
JAW = {2.64: 0.100, 2.72: 0.072, 2.75: 0.060}
#: Eye and nostril: x and z of the middle, and how large they show along the head and across it. The orbit is the dark
#: rim of the lids, the iris shows between them.
FACE = {
    "orbit": (2.597, 1.192, 0.039, 0.028),
    "iris": (2.597, 1.192, 0.030, 0.024),
    "pupil": (2.597, 1.192, 0.010, 0.010),
    "naris": (2.764, 1.116, 0.015, 0.013),
}
#: Level cuts through the legs at a height: from front to back and from side to side, and how far the middle lies ahead
#: of the line from joint to joint and beside it. The evidence allows 12 percent more or less.
LIMBS = {
    ("lh", 0.72): (0.228, 0.291, -0.015, -0.004),
    ("lh", 0.40): (0.190, 0.192, -0.009, 0.018),
    ("lh", 0.22): (0.176, 0.219, -0.003, 0.007),
    ("lf", 0.72): (0.376, 0.262, 0.036, 0.047),
    ("lf", 0.38): (0.202, 0.159, -0.020, -0.001),
    ("lf", 0.19): (0.153, 0.212, -0.009, 0.013),
}
#: Length and width of the soles with their hooves, and their rear and front edge from the middle, at 15, 50 and 85
#: percent of the width from the inner side.
SOLES = {
    "lh": (0.330, 0.297, ((-0.121, 0.125), (-0.165, 0.165), (-0.119, 0.121))),
    "lf": (0.195, 0.290, ((-0.098, 0.053), (-0.064, 0.094), (-0.098, 0.043))),
}
#: The hooves of a foot from the inner to the outer one: by how many degrees each points outward, its length and width,
#: and how high it reaches above the ground.
HOOVES = {
    "lh": ((-10, 0.084, 0.068, 0.050), (0, 0.080, 0.068, 0.048), (15, 0.072, 0.062, 0.044)),
    "lf": ((-50, 0.068, 0.070, 0.048), (-7, 0.072, 0.072, 0.050)),
}
#: The plates, counted from the head: middle of the lower edge, by how many degrees this edge rises to the front and the
#: blade leans outward, the rear end, front end and height of the blade from there, its area from the side, how deep the
#: middle of the lower edge lies in the hide, and the median thickness at 15, 50 and 90 percent of the height.
PLATES = [
    ((2.399, -0.012, 1.297), 14.4, 5, -0.021, 0.024, 0.099, 0.0037, 0.032, (0.0082, 0.0060, 0.0019)),
    ((2.351, 0.012, 1.280), 16.7, 5, -0.025, 0.022, 0.109, 0.0043, 0.037, (0.0087, 0.0082, 0.0039)),
    ((2.299, -0.014, 1.266), 17.1, 5, -0.024, 0.030, 0.109, 0.0046, 0.036, (0.0105, 0.0078, 0.0018)),
    ((2.242, 0.013, 1.247), 17.2, 6, -0.030, 0.027, 0.121, 0.0056, 0.039, (0.0094, 0.0069, 0.0033)),
    ((2.158, -0.020, 1.226), 16.3, 8, -0.113, 0.049, 0.118, 0.0135, 0.034, (0.0281, 0.0173, 0.0044)),
    ((2.034, 0.019, 1.191), 13.2, 15, -0.102, 0.083, 0.125, 0.0184, 0.034, (0.0172, 0.0110, 0.0027)),
    ((1.882, -0.017, 1.150), 3.9, 14, -0.100, 0.099, 0.262, 0.0366, 0.052, (0.0106, 0.0070, 0.0035)),
    ((1.704, 0.018, 1.167), -15.9, 13, -0.145, 0.138, 0.353, 0.0694, 0.066, (0.0155, 0.0078, 0.0057)),
    ((1.479, -0.010, 1.302), -35.3, 14, -0.192, 0.184, 0.461, 0.1158, 0.082, (0.0105, 0.0080, 0.0055)),
    ((1.161, 0.012, 1.516), -24.4, 13, -0.216, 0.257, 0.496, 0.1433, 0.090, (0.0203, 0.0138, 0.0102)),
    ((0.730, -0.012, 1.675), -12.6, 15, -0.219, 0.269, 0.469, 0.1520, 0.082, (0.0150, 0.0083, 0.0042)),
    ((0.253, 0.014, 1.734), -6.0, 14, -0.276, 0.188, 0.487, 0.1658, 0.084, (0.0160, 0.0094, 0.0041)),
    ((-0.257, -0.024, 1.783), 1.4, 11, -0.381, 0.203, 0.616, 0.2294, 0.092, (0.0109, 0.0119, 0.0064)),
    ((-0.774, 0.020, 1.783), 3.7, 13, -0.303, 0.297, 0.580, 0.2456, 0.092, (0.0205, 0.0141, 0.0105)),
    ((-1.260, -0.019, 1.733), 6.8, 13, -0.284, 0.162, 0.530, 0.1484, 0.084, (0.0201, 0.0087, 0.0049)),
    ((-1.672, 0.023, 1.719), 6.8, 11, -0.253, 0.175, 0.373, 0.1173, 0.061, (0.0239, 0.0121, 0.0055)),
    ((-1.988, -0.023, 1.689), 11.8, 12, -0.151, 0.121, 0.239, 0.0438, 0.037, (0.0134, 0.0085, 0.0050)),
    ((-2.182, 0.023, 1.654), 13.2, 8, -0.127, 0.079, 0.169, 0.0248, 0.028, (0.0175, 0.0109, 0.0043)),
    ((-2.324, -0.022, 1.632), 13.5, 6, -0.067, 0.048, 0.096, 0.0084, 0.018, (0.0070, 0.0079, 0.0040)),
]
#: Rear and front edge of each plate at 22 percent of its height, and both at 88 percent. Here every plate looks
#: different when it is turned, so these edges tell which end is the front. The model follows the photographs of the
#: bones. Nine plates of the mounted skeleton stand the other way round, and for 8 to 10 the front end is chosen. Gaps
#: in the edge of a bone that are narrower than 12 percent of its height count as filled.
EDGES = [
    (-0.019, 0.022, -0.016, 0.018),
    (-0.022, 0.021, -0.018, 0.015),
    (-0.019, 0.025, -0.018, 0.017),
    (-0.026, 0.024, -0.028, 0.011),
    (-0.080, 0.049, -0.095, -0.002),
    (-0.080, 0.074, -0.093, 0.065),
    (-0.076, 0.086, -0.049, 0.046),
    (-0.097, 0.105, -0.098, 0.065),
    (-0.150, 0.141, -0.077, 0.090),
    (-0.155, 0.164, -0.069, 0.120),
    (-0.166, 0.243, -0.168, 0.011),
    (-0.263, 0.169, -0.231, 0.001),
    (-0.283, 0.169, -0.373, -0.141),
    (-0.280, 0.297, -0.294, -0.114),
    (-0.207, 0.115, -0.189, -0.014),
    (-0.201, 0.169, -0.252, -0.013),
    (-0.123, 0.116, -0.132, -0.027),
    (-0.099, 0.079, -0.108, -0.007),
    (-0.055, 0.045, -0.052, 0.028),
]
#: The body that carries the vertebra below the middle of each plate, and the last link of the tail for all four spikes.
CARRIERS = dict.fromkeys(range(1, 9), "neck") | dict.fromkeys(range(9, 14), "torso")
CARRIERS |= {14: "tail_1", 15: "tail_2", 16: "tail_2", 17: "tail_3", 18: "tail_3", 19: "tail_4"}
#: The front and the rear pair of tail spikes: tip of the left one, length of the bone, how much of it stands out of the
#: hide, by how many degrees it rises and points outward from the tail, and its width from front to back and from side
#: to side at 15, 50 and 90 percent of its length from the foot.
SPIKES = {
    1: ((-2.599, 0.315, 1.756), 0.378, 0.365, 25, 57, ((0.090, 0.061), (0.056, 0.047), (0.029, 0.025))),
    2: ((-2.829, 0.226, 1.730), 0.348, 0.337, 28, 41, ((0.047, 0.052), (0.038, 0.038), (0.025, 0.022))),
}
#: Centers (x, z) of the two vertebrae before and behind each joint of neck and tail in the standing pose.
VERTEBRAE = {
    "neck": ((1.506, 1.139), (1.404, 1.198)),  # last of the neck, first of the back
    "tail_1": ((-0.459, 1.579), (-0.521, 1.584)),  # tail vertebrae 5 and 6
    "tail_2": ((-1.107, 1.616), (-1.172, 1.615)),  # 14 and 15
    "tail_3": ((-1.819, 1.590), (-1.880, 1.590)),  # 24 and 25
    "tail_4": ((-2.251, 1.574), (-2.308, 1.570)),  # 32 and 33
}
#: Inside angles at both stops.
STOPS = {"lh": (60, 175), "lf": (60, 170)}
#: Weight of each body from the volumes of the reconstructed animal and the densities of Dempsey et al.
PARTS = {
    "torso": 1013.0,
    "neck": 89.2,
    "tail_1": 110.4,
    "tail_2": 57.6,
    "tail_3": 14.8,
    "tail_4": 9.8,
    "lh_upper": 62.0,
    "lh_lower": 18.7,
    "lh_foot": 10.7,
    "lf_upper": 23.3,
    "lf_lower": 10.5,
    "lf_foot": 7.4,
}
#: Share of the weight on the hind feet at rest: lowest, highest.
HIND_LOAD = (0.61, 0.70)
#: Share of critical damping in the joints of neck and tail. It is chosen.
DAMPING_SHARE = {
    "neck_pitch": 0.37,
    "neck_yaw": 0.30,
    "tail_1_yaw": 0.18,
    "tail_1_pitch": 0.13,
    "tail_2_yaw": 0.18,
    "tail_3_yaw": 0.27,
    "tail_3_pitch": 0.20,
    "tail_4_yaw": 0.42,
}
#: How far the hidden bodies may lie inside the hide and stand out of it at the widest, highest and lowest point of each
#: cut. A row of ellipsoids cannot follow the hide more closely where two of them meet.
HIDDEN_WITHIN_M, HIDDEN_BEYOND_M = 0.20, 0.10
MIRROR = np.array([1, -1, 1])


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


@pytest.fixture(scope="module")
def standing(model):
    """Every joint at zero: the pose of the evidence."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data


def place(data, body):
    """Joint of a body, forward from the hip joints."""
    return data.body(body).xpos - [data.body("lh_upper").xpos[0], 0, 0]


def skin_triangles(model, name, vertices):
    """Corners of the triangles of one skin, out of the vertices of all skins."""
    skin = model.skin(name)
    points = np.array(vertices, float).reshape(-1, 3)[skin.vertadr[0] :][: skin.vertnum[0]]
    return points[model.skin_face[skin.faceadr[0] :][: skin.facenum[0]]]


def mesh_triangles(model, data, name):
    """Corners of the triangles of one drawn mesh."""
    geom = model.geom(name)
    mesh = model.mesh(geom.dataid[0])
    return mesh_points(model, data, geom.id)[model.mesh_face[mesh.faceadr[0] :][: mesh.facenum[0]]]


@pytest.fixture(scope="module")
def drawn(model, standing):
    """Triangles of each drawn mesh and skin in the standing pose, forward from the hip joints."""
    hips = [standing.body("lh_upper").xpos[0], 0, 0]
    meshes = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
    surfaces = {name: mesh_triangles(model, standing, name) for name in (model.geom(i).name for i in meshes)}
    for name in (model.skin(i).name for i in range(model.nskin)):
        surfaces[name] = skin_triangles(model, name, model.skin_vert)
    return {name: triangles - hips for name, triangles in surfaces.items()}


@pytest.fixture(scope="module")
def hide(drawn):
    """The drawn trunk, neck and tail."""
    return drawn["axial_hide"]


def crossings(triangles, axis, value):
    """Where the edges of triangles cross a plane."""
    return edge_crossings(triangles.reshape(-1, 3), np.roll(triangles, -1, axis=1).reshape(-1, 3), axis, value)


def inside(points, triangles):
    """Which points a closed surface holds. Seen from such a point, its triangles cover the full sphere."""
    turns = []
    for point in points:
        a, b, c = np.moveaxis(triangles - point, 1, 0)
        x, y, z = (np.linalg.norm(side, axis=1) for side in (a, b, c))
        volume = (a * np.cross(b, c)).sum(axis=1)
        solid = np.arctan2(volume, x * y * z + (a * b).sum(1) * z + (b * c).sum(1) * x + (c * a).sum(1) * y)
        turns.append(solid.sum() / (2 * np.pi))
    return np.array(turns) > 0.5


def cut_each_other(one, other):
    """Whether an edge of one surface passes through a triangle of the other."""

    def volume(a, b, c, d):
        return (np.cross(b - a, c - a) * (d - a)).sum(axis=-1)

    # Only triangles in the space that both surfaces share can meet.
    low = np.maximum(one.min(axis=(0, 1)), other.min(axis=(0, 1)))
    high = np.minimum(one.max(axis=(0, 1)), other.max(axis=(0, 1)))
    one, other = (s[((s.min(axis=1) <= high) & (s.max(axis=1) >= low)).all(axis=1)] for s in (one, other))
    for edges, faces in ((one, other), (other, one)):
        start, end = edges.reshape(-1, 1, 3), np.roll(edges, -1, axis=1).reshape(-1, 1, 3)
        a, b, c = np.moveaxis(faces, 1, 0)
        # Both ends lie on different sides of the triangle, and all three of its sides turn the same way round the edge.
        parted = volume(a, b, c, start) * volume(a, b, c, end) < 0
        turns = sum(np.sign(volume(start, end, *side)) for side in ((a, b), (b, c), (c, a)))
        if (parted & (np.abs(turns) == 3)).any():
            return True
    return False


def flat(drawn, number):
    """Triangles of one plate in its own axes, and these axes: forward along its lower edge, up it and through it."""
    base, rise, *_ = PLATES[number - 1]
    blade = drawn[f"plate_{number:02d}"] - base
    # Through the blade its points spread least.
    points = blade.reshape(-1, 3)
    through = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][2]
    along = np.array((np.cos(np.radians(rise)), 0, np.sin(np.radians(rise))))
    up = np.cross(through, along)
    axes = np.column_stack((along, up * np.sign(up[2]), through))
    return blade @ axes, axes


def side_area(blade):
    """Area of a plate seen from the side. Its two faces cover it twice."""
    return np.abs(np.linalg.det(blade[:, 1:, :2] - blade[:, :1, :2])).sum() / 4


def spike(pair, side):
    """Tip of a tail spike and its axes: from the foot to the tip, to its front edge and square to both."""
    tip, _, _, rise, outward, _ = SPIKES[pair]
    rise, outward = np.radians((rise, outward))
    along = np.array((-np.cos(rise) * np.cos(outward), side * np.cos(rise) * np.sin(outward), np.sin(rise)))
    # The front edge points as far forward as it can square to the spike.
    front = (1, 0, 0) - along[0] * along
    front /= np.linalg.norm(front)
    return np.array(tip) * (1, side, 1), np.column_stack((along, front, np.cross(along, front)))


def cut(hide, x):
    """Lowest and highest point, greatest width and area of a cut across the body."""
    ends = transverse_section(hide, x)[..., 1:]
    bottom, top = ends[..., 1].min(), ends[..., 1].max()
    (y1, z1), (y2, z2) = np.moveaxis(ends - [0, (bottom + top) / 2], 0, -1)
    return bottom, top, np.ptp(ends[..., 0]), np.abs(y1 * z2 - y2 * z1).sum() / 2


def stands_out(one, other):
    """How far one closed outline stands out of another. Each is given by the two ends of all its lines."""
    start, along = other[:, 0], other[:, 1] - other[:, 0]
    points = one.reshape(-1, 1, 2) - start
    share = np.clip((points * along).sum(axis=-1) / np.maximum((along**2).sum(axis=-1), 1e-12), 0, 1)
    away = np.linalg.norm(points - share[..., None] * along, axis=-1).min(axis=1)
    # A level ray from a point outside crosses the other outline an even number of times.
    crosses = (points[..., 1] >= 0) != (points[..., 1] >= along[:, 1])
    ahead = (along[:, 0] * points[..., 1] > along[:, 1] * points[..., 0]) == (along[:, 1] > 0)
    return away[(crosses & ahead).sum(axis=1) % 2 == 0].max(initial=0)


def inside_angle(data, leg):
    upper, middle, lower = (data.body(f"{leg}_{part}").xpos for part in ("upper", "lower", "foot"))
    thigh, shin = upper - middle, lower - middle
    return np.degrees(np.arccos(thigh @ shin / np.linalg.norm(thigh) / np.linalg.norm(shin)))


@pytest.fixture(scope="module")
def measured(model, standing, hide):
    hip, knee, ankle, shoulder, elbow, wrist = (
        place(standing, f"{leg}_{part}") for leg in ("lh", "lf") for part in ("upper", "lower", "foot")
    )
    forward = [standing.body("lh_upper").xpos[0], 0, 0]
    beak, tail_tip = (standing.site(name).xpos - forward for name in ("snout", "tail_tip"))
    points = hide.reshape(-1, 3)
    widest = points[points[:, 1].argmax()]
    under = points[(points[:, 0] > 0) & (points[:, 0] < shoulder[0])]
    middle_of_tail = np.mean(cut(hide, -1.24)[:2])
    center = standing.subtree_com[model.body("torso").id] - forward
    weight = {model.body(i).name: model.body_mass[i] for i in range(model.nbody)}
    # The compiled model adds the head to the neck, so its weight comes from the file.
    (head,) = ET.parse(MODEL_PATH).iterfind(".//geom[@name='axial_collision_skull']")
    return {
        "hip joints above the ground": hip[2],
        "shoulder joints above the ground": shoulder[2],
        "shoulder joints ahead of the hip joints": shoulder[0],
        "between the hip joints": 2 * hip[1],
        "between the shoulder joints": 2 * shoulder[1],
        "hip joint to knee joint": np.linalg.norm(hip - knee),
        "knee joint to ankle joint": np.linalg.norm(knee - ankle),
        "shoulder joint to elbow joint": np.linalg.norm(shoulder - elbow),
        "elbow joint to wrist joint": np.linalg.norm(elbow - wrist),
        "ankle joints above the ground": ankle[2],
        "wrist joints above the ground": wrist[2],
        "inside angle of the knee": inside_angle(standing, "lh"),
        "inside angle of the elbow": inside_angle(standing, "lf"),
        "knee ahead of the hip joint": knee[0],
        "elbow behind the shoulder joint": shoulder[0] - elbow[0],
        "ankles beside the midline": ankle[1],
        "wrists beside the midline": wrist[1],
        "beak to tail tip": beak[0] - tail_tip[0],
        "beak ahead of the hip joints": beak[0],
        "beak above the ground": beak[2],
        "tail tip behind the hip joints": -tail_tip[0],
        "tail tip above the ground": tail_tip[2],
        "middle of the tail 1.24 m behind the hip joints": middle_of_tail,
        "top of the back": points[:, 2].max(),
        "lowest place of the belly": under[:, 2].min(),
        "greatest width, over the front corners of the hip blades": 2 * widest[1],
        "greatest width ahead of the hip joints": widest[0],
        "width of the head": 2 * points[points[:, 0] > beak[0] - 0.335][:, 1].max(),
        "highest plate above the ground": standing.site("plate_apex").xpos[2],
        "weight": model.body_mass.sum(),
        "each hind limb": sum(weight[f"lh_{part}"] for part in ("upper", "lower", "foot")),
        "each forelimb": sum(weight[f"lf_{part}"] for part in ("upper", "lower", "foot")),
        "head": float(head.attrib["mass"]),
        "center of mass ahead of the hip joints": center[0],
        "center of mass below the hip joints": hip[2] - center[2],
    }


@pytest.mark.parametrize("name", PROPORTIONS)
def test_each_proportion_lies_in_its_range_and_close_to_the_best_value(measured, name):
    best, low, high, close = PROPORTIONS[name]
    assert low - 1e-4 <= measured[name] <= high + 1e-4
    assert measured[name] == pytest.approx(best, abs=close)


@pytest.mark.parametrize("x", CUTS)
def test_each_cut_through_the_hide_has_its_height_width_and_area(hide, x):
    bottom, top, width, area = cut(hide, x)
    np.testing.assert_allclose((bottom, top, width), CUTS[x][:3], atol=0.01)
    assert area == pytest.approx(CUTS[x][3], rel=0.05)


@pytest.mark.parametrize("x", SHAPES)
def test_the_cuts_through_hips_and_shoulders_have_their_shape(hide, x):
    bottom, top, *_ = cut(hide, x)
    ends = transverse_section(hide, x)[..., 1:]
    for share, width in zip(SHARES, SHAPES[x], strict=True):
        across = edge_crossings(ends[:, 0], ends[:, 1], 1, bottom + share * (top - bottom))
        assert across[:, 0].max() == pytest.approx(width, abs=0.012), share


def test_added_muscle_moves_the_trunk_out_by_at_most_5_cm_and_nothing_lies_more_than_1_cm_inside(hide):
    """Measured square to the outlines close round the bones, at every centimeter from the tail to the neck. Round the
    front corner of the hip blade each cut stands out by at least 2 cm, at the shoulder blade by at least 8 mm."""
    table = np.array([(*CUTS[x][:2], *np.divide(widths, 1000)) for x, widths in OUTLINES.items()])
    for x in np.arange(-45, 139) / 100:
        bottom, top, *widths = (np.interp(x, list(OUTLINES), column) for column in table.T)
        left = np.column_stack((widths, bottom + LEVELS * (top - bottom)))
        around = np.concatenate((left, left[::-1] * (-1, 1)))
        close = np.stack((around, np.roll(around, -1, axis=0)), axis=1)
        ends = transverse_section(hide, x)[..., 1:]
        # Without the added muscle the hide would stand out by at most 10 mm at the hips and 5 mm at the shoulders.
        least = 0.02 if 0.15 <= x <= 0.66 else 0.008 if 0.95 <= x <= 1.10 else 0
        assert least <= stands_out(ends, close) <= 0.05 and stands_out(close, ends) <= 0.01, f"{x:.2f}"


def test_no_upright_line_shows_on_the_trunk(model, standing, hide):
    """The skin is shaded with smooth normals, and an upright line shows where they turn quickly along the body. In
    trial shapes with a line of 5 cm or more they turned by at least 8.9 degrees per centimeter."""
    scene = mujoco.MjvScene(model, maxgeom=1000)
    camera, everything = mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL
    mujoco.mjv_updateScene(model, standing, mujoco.MjvOption(), None, camera, everything, scene)
    normals = skin_triangles(model, "axial_hide", scene.skinnormal)
    # The way along the body inside each triangle, made up of its edges.
    along = np.linalg.pinv(np.diff(hide, axis=1))[:, :1]
    way, turn = (np.linalg.norm(along @ np.diff(corners, axis=1), axis=-1)[:, 0] for corners in (hide, normals))
    x = hide[..., 0].mean(axis=1)
    trunk = (x > -0.45) & (x < 1.38)
    turn, x = np.degrees(turn[trunk] / way[trunk]) / 100, x[trunk]
    assert turn.max() < 8.8, f"{x[turn.argmax()]:.2f}"


@pytest.mark.parametrize("x", HEAD)
def test_the_head_has_the_size_of_the_skull_and_the_jaw_under_its_skin(drawn, x):
    cuts = [transverse_section(drawn[part], x)[..., 1:] for part in HEAD_PARTS if part in drawn]
    ends = np.vstack(cuts).reshape(-1, 2)
    assert len(ends), f"no head at {x}"
    bottom, top = ends[:, 1].min(), ends[:, 1].max()
    np.testing.assert_allclose((bottom, top, np.ptp(ends[:, 0])), HEAD[x][:3], atol=0.01)
    # At each height the widest part counts, and in the mouth there is none.
    step = (top - bottom) / 100
    heights = bottom + step * (np.arange(100) + 0.5)
    rows = [[edge_crossings(part[:, 0], part[:, 1], 1, z)[:, 0].max(initial=0) for part in cuts] for z in heights]
    assert 2 * step * np.max(rows, axis=1).sum() == pytest.approx(HEAD[x][3], rel=0.06, abs=1e-4)


def test_the_lower_jaw_is_as_wide_as_its_bones_and_ends_in_horn_like_the_upper_one(drawn):
    jaw = np.concatenate([drawn[part] for part in ("dentary", "lower_beak") if part in drawn])
    for x, width in JAW.items():
        assert 2 * crossings(jaw, 0, x)[:, 1].max(initial=0) == pytest.approx(width, abs=0.004), x
    for horn in ("upper_beak", "lower_beak"):
        assert horn in drawn and drawn[horn][..., 0].min() == pytest.approx(2.74, abs=0.01), horn


def test_eyes_and_nostrils_have_the_place_and_the_size_of_those_on_the_skull(model, standing, hide):
    hips = standing.body("lh_upper").xpos * (1, 0, 0)
    for (mark, (x, z, *_)), side in product(FACE.items(), "lr"):
        found = (standing.geom(f"{side}_{mark}").xpos - hips)[[0, 2]]
        np.testing.assert_allclose(found, (x, z), atol=0.003, err_msg=mark)
    # What shows of a mark ends at the skin or at the mark under it. Two arcs over its middle, along the head and across
    # it, find these ends.
    turns = np.radians(np.arange(-90, 91, 2))
    below = []
    for mark, (*_, length, height) in FACE.items():
        geom, size = standing.geom(f"l_{mark}"), model.geom(f"l_{mark}").size
        for axis, best in ((0, length), (2, height)):
            arc = np.zeros((len(turns), 3))
            arc[:, axis], arc[:, 1] = size[axis] * np.sin(turns), size[1] * np.cos(turns)
            points = arc @ geom.xmat.reshape(3, 3).T + geom.xpos
            hidden = inside(points - hips, hide)
            for other, radii in below:
                hidden |= (((points - other.xpos) @ other.xmat.reshape(3, 3) / radii) ** 2).sum(axis=1) < 1
            assert np.ptp(arc[~hidden, axis]) == pytest.approx(best, abs=0.003), mark
        below.append((geom, size))


@pytest.mark.parametrize("leg, z", LIMBS)
def test_the_legs_are_as_thick_as_the_flesh_round_their_bones(standing, drawn, leg, z):
    ends = crossings(drawn[f"{leg}_hide"], 2, z)[:, :2]
    low, high = ends.min(axis=0), ends.max(axis=0)
    x, y, heights = np.transpose([place(standing, f"{leg}_{part}") for part in ("foot", "lower", "upper")])
    beside = (low + high) / 2 - (np.interp(z, heights, x), np.interp(z, heights, y))
    np.testing.assert_allclose((*(high - low), *beside), LIMBS[leg, z], atol=0.004)


@pytest.mark.parametrize("leg", SOLES)
def test_the_drawn_feet_stand_on_broad_soles_with_hooves_in_front(drawn, hide, leg):
    length, width, edges = SOLES[leg]
    skin = drawn[f"{leg}_hide"]
    hooves = [surface for name, surface in drawn.items() if name.startswith((f"{leg}_nail", f"{leg}_ungual"))]
    assert len(hooves) == len(HOOVES[leg])
    foot = np.concatenate((skin, *hooves))
    points = foot.reshape(-1, 3)
    assert 0 < points[:, 2].min() < 0.003
    # The rim of the sole curves up a little, so the lowest three centimeters of the foot count.
    rim = points[points[:, 2] < 0.03][:, :2]
    low, high = rim.min(axis=0), rim.max(axis=0)
    np.testing.assert_allclose(high - low, (length, width), atol=0.012)
    for share, edge in zip((0.15, 0.5, 0.85), edges, strict=True):
        ends = crossings(foot, 1, low[1] + share * (high - low)[1])
        ends = ends[ends[:, 2] < 0.03][:, 0] - (low + high)[0] / 2
        np.testing.assert_allclose((ends.min(), ends.max()), edge, atol=0.005, err_msg=str(share))
    for hoof, (outward, *size) in zip(sorted(hooves, key=lambda hoof: hoof[..., 1].mean()), HOOVES[leg], strict=True):
        corners = hoof.reshape(-1, 3)
        ahead = np.array((np.cos(np.radians(outward)), np.sin(np.radians(outward))))
        found = np.ptp(corners[:, :2] @ ahead), np.ptp(corners[:, :2] @ (-ahead[1], ahead[0])), corners[:, 2].max()
        np.testing.assert_allclose(found, size, atol=0.003, err_msg=str(outward))
        assert inside(corners[corners[:, 0].argsort()][[0, -1]], skin).tolist() == [True, False]
    # The leg begins inside the trunk.
    top = skin.reshape(-1, 3)[skin[..., 2].reshape(-1) > skin[..., 2].max() - 0.001]
    assert len(top) > 40 and inside(top, hide).all()


@pytest.mark.parametrize("number", range(1, len(PLATES) + 1))
def test_each_plate_has_the_outline_the_thickness_and_the_place_of_its_bone(model, drawn, hide, number):
    base, _, lean, rear, front, height, area, depth, thickness = PLATES[number - 1]
    assert model.body(model.geom(f"plate_{number:02d}").bodyid[0]).name == CARRIERS[number]
    blade, axes = flat(drawn, number)
    up = axes[:, 1]
    # Plates 8 and 9 lean out a little more, so that they pass each other when the neck is raised and turned.
    assert np.degrees(np.arcsin(up[1])) == pytest.approx(np.sign(base[1]) * lean, abs=2.1 if number in (8, 9) else 0.2)
    low, high = blade.min(axis=(0, 1)), blade.max(axis=(0, 1))
    np.testing.assert_allclose((low[0], high[0], low[1], high[1]), (rear, front, 0, height), atol=0.002)
    assert side_area(blade) == pytest.approx(area, rel=0.04)
    edges = [edge(crossings(blade, 1, share * height)[:, 0]) for share in (0.22, 0.88) for edge in (np.min, np.max)]
    np.testing.assert_allclose(edges, EDGES[number - 1], atol=0.025 * (front - rear))
    for share, best, close in zip((0.15, 0.5, 0.9), thickness, (0.0025, 0.001, 0.001), strict=True):
        ends = crossings(blade, 1, share * height)
        faces = [ends[ends[:, 2] * face > 0] for face in (-1, 1)]
        steps = np.linspace(ends[:, 0].min(), ends[:, 0].max(), 101)
        sides = [np.interp(steps, *side[side[:, 0].argsort()][:, [0, 2]].T) for side in faces]
        assert np.median(sides[1] - sides[0]) == pytest.approx(best, abs=close), share
    assert inside(base + np.outer((depth - 0.01, depth + 0.01), up), hide).tolist() == [True, False]


def test_no_two_plates_are_alike(drawn):
    blades = [flat(drawn, number)[0] for number in range(1, len(PLATES) + 1)]
    sizes = [(*np.ptp(blade, axis=(0, 1))[:2], side_area(blade)) for blade in blades]
    for one, other in combinations(np.array(sizes), 2):
        assert np.abs(one / other - 1).max() > 0.03


@pytest.mark.parametrize("side", (1, -1))
@pytest.mark.parametrize("pair", SPIKES)
def test_each_tail_spike_has_the_size_the_direction_and_the_place_of_its_bone(model, drawn, hide, pair, side):
    _, length, free, *_, widths = SPIKES[pair]
    tip, axes = spike(pair, side)
    name = f"caudal_spike_{pair}_{'l' if side > 0 else 'r'}"
    assert model.body(model.geom(name).bodyid[0]).name == "tail_4"
    upright = (drawn[name] - tip) @ axes
    points = upright.reshape(-1, 3)
    np.testing.assert_allclose(points[points[:, 0].argmax()], 0, atol=0.001)
    for share, width in zip((0.15, 0.5, 0.9), widths, strict=True):
        ends = crossings(upright, 0, (share - 1) * length)[:, 1:]
        np.testing.assert_allclose(np.ptp(ends, axis=0), width, atol=0.002, err_msg=str(share))
        np.testing.assert_allclose((ends.min(axis=0) + ends.max(axis=0)) / 2, 0, atol=0.004, err_msg=str(share))
    assert inside(tip - np.outer((free - 0.006, free + 0.006), axes[:, 0]), hide).tolist() == [False, True]
    # Left and right spike touch only inside the tail.
    beyond = drawn[name][drawn[name][..., 1] * side <= 0]
    assert len(beyond) and inside(beyond, hide).all()


def test_plates_and_spikes_pass_each_other_and_stay_in_the_hide_up_to_every_stop(model, standing):
    """The neck and all links of the tail bend together."""
    hips = standing.body("lh_upper").xpos * (1, 0, 0)
    roots = {f"plate_{number:02d}": base for number, (base, *_) in enumerate(PLATES, 1)}
    for pair, side in product(SPIKES, (1, -1)):
        tip, axes = spike(pair, side)
        roots[f"caudal_spike_{pair}_{'l' if side > 0 else 'r'}"] = tip - SPIKES[pair][1] * axes[:, 0]
    bodies = {name: model.geom(name).bodyid[0] for name in roots}
    own = {
        name: (roots[name] + hips - standing.xpos[body]) @ standing.xmat[body].reshape(3, 3)
        for name, body in bodies.items()
    }
    data = mujoco.MjData(model)
    scene = mujoco.MjvScene(model, maxgeom=model.ngeom + model.nskin)
    view = mujoco.MjvOption(), None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_DYNAMIC
    for yaw, pitch in product((-1, 0, 1), repeat=2):
        for name in DAMPING_SHARE:
            data.joint(name).qpos[0] = model.joint(name).range[1] * (yaw if name.endswith("yaw") else pitch)
        mujoco.mj_forward(model, data)
        mujoco.mjv_updateScene(model, data, *view, scene)
        moved = [data.xpos[body] + data.xmat[body].reshape(3, 3) @ own[name] for name, body in bodies.items()]
        assert inside(moved, skin_triangles(model, "axial_hide", scene.skinvert)).all(), (yaw, pitch)
        parts = {name: mesh_triangles(model, data, name) for name in roots}
        for one, other in combinations(parts, 2):
            # The feet of a left and a right spike meet inside the tail.
            if one.startswith("plate") or one[:-1] != other[:-1]:
                assert not cut_each_other(parts[one], parts[other]), (one, other, yaw, pitch)


def test_every_drawn_surface_is_closed_and_faces_outward(drawn):
    for name, triangles in drawn.items():
        assert np.linalg.det(triangles - triangles.mean(axis=(0, 1))).sum() > 0, name
        # Every edge joins two triangles that run along it in opposite directions. Points may lie on each other where
        # the pattern has a seam.
        place = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(-1, 3)
        edges = np.concatenate([place[:, [0, 1]], place[:, [1, 2]], place[:, [2, 0]]])
        there, back = (set(map(tuple, side)) for side in (edges, edges[:, ::-1]))
        assert there == back and len(there) == len(edges), name


def test_the_skins_are_bound_to_the_joints_where_they_stand(model, standing):
    """The skins of the legs have their own file, so a changed skeleton needs new ones."""
    np.testing.assert_allclose(model.skin_bonebindpos, standing.xpos[model.skin_bonebodyid], atol=1e-4)
    np.testing.assert_allclose(model.skin_bonebindquat, standing.xquat[model.skin_bonebodyid], atol=1e-6)


def test_neck_and_tail_bend_midway_between_two_vertebrae(model, standing, hide):
    hips = standing.body("lh_upper").xpos[0]
    for body, vertebrae in VERTEBRAE.items():
        first, count = model.body(body).jntadr[0], model.body(body).jntnum[0]
        assert count > 0
        for joint in range(first, first + count):
            x, y, z = standing.xanchor[joint] - [hips, 0, 0]
            np.testing.assert_allclose((x, y, z), np.insert(np.mean(vertebrae, axis=0), 1, 0), atol=0.002)
            bottom, top, *_ = cut(hide, x)
            assert bottom < z < top


@pytest.mark.parametrize("leg", STOPS)
def test_knee_and_elbow_stop_where_those_of_a_relative_do(model, leg):
    data = mujoco.MjData(model)
    joint = model.joint(f"{leg}_flex")
    found = []
    for stop in joint.range:
        data.qpos[joint.qposadr[0]] = stop
        mujoco.mj_kinematics(model, data)
        found.append(inside_angle(data, leg))
    np.testing.assert_allclose(sorted(found), STOPS[leg], atol=0.1)


def test_the_hidden_bodies_stay_close_to_the_hide(model, standing, hide):
    """Nine ellipsoids carry the weight of trunk, neck, head and tail, and touch the ground in place of the hide."""
    hips = standing.body("lh_upper").xpos[0]
    bodies = [standing.geom(i) for i in range(model.ngeom) if model.geom(i).name.startswith("axial_collision_")]
    assert len(bodies) == 9
    centers = np.array([body.xpos for body in bodies]) - [hips, 0, 0]
    turns = np.array([body.xmat.reshape(3, 3) for body in bodies])
    radii = np.array([model.geom(body.id).size for body in bodies])
    shapes = np.einsum("nij,nj,nkj->nik", turns, radii**2, turns)
    for x in np.arange(-2.85, 2.75, 0.05):
        ahead = x - centers[:, 0]
        left = 1 - ahead**2 / shapes[:, 0, 0]
        # Where no body is cut, the nearest one stands for the row.
        here = left > 0 if (left > 0).any() else left == left.max()
        share = np.sqrt(np.maximum(left[here], 0))
        width = np.sqrt(shapes[here, 1, 1]) * share
        middle = centers[here, 2] + shapes[here, 0, 2] / shapes[here, 0, 0] * ahead[here]
        height = np.sqrt(shapes[here, 2, 2] - shapes[here, 0, 2] ** 2 / shapes[here, 0, 0]) * share
        bottom, top, whole_width, _ = cut(hide, x)
        out = width.max() - whole_width / 2, (middle + height).max() - top, bottom - (middle - height).min()
        assert -HIDDEN_WITHIN_M < min(out) and max(out) < HIDDEN_BEYOND_M, f"{x:.2f}"


@pytest.mark.parametrize("part", ("upper", "lower"))
@pytest.mark.parametrize("leg", ("lh", "lf"))
def test_the_hidden_shapes_of_the_legs_lie_inside_the_drawn_ones(model, standing, drawn, hide, leg, part):
    """Capsules touch the ground in place of the skin. They stand out of it by less than 4 mm."""
    guard = standing.geom(f"{leg}_{part}_guard")
    size = model.geom(guard.id).size - [0.004, 0, 0]
    turns = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    points = [(size[0] * np.cos(turn), size[0] * np.sin(turn), h * size[1]) for turn in turns for h in (-1, 0, 1)]
    points = points @ guard.xmat.reshape(3, 3).T + guard.xpos - [standing.body("lh_upper").xpos[0], 0, 0]
    assert (inside(points, drawn[f"{leg}_hide"]) | inside(points, hide)).all()


def test_each_body_has_the_weight_of_its_flesh_bones_and_plates(model):
    """The hand is lighter: it points straight ahead here, and the evidence measures the box round a turned one."""
    for body, weight in PARTS.items():
        assert model.body(body).mass[0] == pytest.approx(weight, rel=0.03, abs=0.7), body


def test_two_thirds_of_the_weight_rest_on_the_hind_feet(model):
    at_rest = summarize(trial(model, walking=False, seconds=4), walking=False, start=2.0)
    assert HIND_LOAD[0] <= at_rest["hind_load_fraction"] <= HIND_LOAD[1]


def test_the_springs_of_neck_and_tail_follow_the_weight_they_hold(model, standing):
    inertia = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, standing, inertia)
    sprung = [model.joint(i).name for i in range(model.njnt) if model.jnt_stiffness[i] > 0]
    assert sorted(sprung) == sorted(DAMPING_SHARE)
    for name, share in DAMPING_SHARE.items():
        joint = model.joint(name)
        turn, stiffness = joint.dofadr[0], joint.stiffness[0]
        if name.endswith("pitch"):
            assert 1.9 < np.degrees(abs(standing.qfrc_bias[turn]) / stiffness) < 2.5, name
        critical = 2 * np.sqrt(stiffness * inertia[turn, turn])
        assert joint.damping[0] / critical == pytest.approx(share, abs=0.01), name


def test_every_foot_reaches_its_place_over_the_whole_walk(model):
    """Settling, the first steps and three full strides, without a joint closer than 5 degrees to its stop."""
    data = mujoco.MjData(model)
    controller = WalkController(model)
    low, high = np.moveaxis(model.jnt_range[model.dof_jntid[controller.vidx]], -1, 0)
    for time in np.arange(0, START + 4 * PERIOD, 0.02):
        feet, root, *_ = controller._trajectory(time)
        angles = controller._targets(feet, root)
        assert np.degrees(np.minimum(angles - low, high - angles)).min() > 5, time
        data.qpos[:3] = root
        data.qpos[controller.qidx] = angles
        mujoco.mj_kinematics(model, data)
        np.testing.assert_allclose(data.site_xpos[controller.sites], feet, atol=0.001, err_msg=f"{time:.2f} s")


def test_the_left_and_the_right_side_are_mirror_images(model, standing):
    def turned(turn, size):
        return turn @ np.diag(size) @ turn.T

    pairs = [(leg, leg.replace("l", "r", 1)) for leg in FEET if leg.startswith("l")]
    for left, right in ((f"{a}_{part}", f"{b}_{part}") for a, b in pairs for part in ("upper", "lower", "foot")):
        one, other = model.body(left), model.body(right)
        np.testing.assert_allclose(standing.body(right).xpos, standing.body(left).xpos * MIRROR, atol=1e-9)
        np.testing.assert_allclose(standing.body(right).xipos, standing.body(left).xipos * MIRROR, atol=1e-6)
        assert other.mass[0] == pytest.approx(one.mass[0], rel=1e-6)
        inertia = [turned(standing.body(name).ximat.reshape(3, 3), model.body(name).inertia) for name in (left, right)]
        np.testing.assert_allclose(inertia[1], inertia[0] * np.outer(MIRROR, MIRROR), atol=1e-4, err_msg=left)
        for joint in range(one.jntnum[0]):
            ranges = model.jnt_range[[one.jntadr[0] + joint, other.jntadr[0] + joint]]
            np.testing.assert_array_equal(*ranges)
    for name in ("neck", "tail_1", "tail_2", "tail_3", "tail_4"):
        assert standing.body(name).xpos[1] == 0
    # The plates stand in turn left and right, and both rows weigh about the same.
    assert abs(standing.subtree_com[model.body("torso").id][1]) < 0.002


def test_drawn_and_hidden_shapes_of_left_and_right_are_mirror_images(model, standing, drawn):
    shapes = {name: triangles.reshape(-1, 3) for name, triangles in drawn.items()}
    kinds = mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_CAPSULE
    for geom in np.flatnonzero(np.isin(model.geom_type, kinds)):
        shapes[model.geom(geom).name] = skin_bounds(model, standing, geom)
    other = {"l": "r", "r": "l"}
    for name, points in shapes.items():
        if name.startswith("plate_") or name == "trunk_armour_inertia":  # The plates stand in turn left and right.
            continue
        if name[-2:] in ("_l", "_r"):
            twin = name[:-1] + other[name[-1]]
        else:
            twin = other[name[0]] + name[1:] if name.split("_")[0] in ("l", "r", *FEET) else name
        mirrored, points = np.sort(shapes[twin] * MIRROR, axis=0), np.sort(points, axis=0)
        np.testing.assert_allclose(points, mirrored, atol=2e-5, err_msg=name)
