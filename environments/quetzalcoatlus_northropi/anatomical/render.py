"""Render the level glide, the two banked starts and the website's anatomical views."""

import argparse
import os
import subprocess
from math import degrees
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from environments.shared.demo_skin import load_model_with_skin
from environments.shared.model_id import ModelId
from environments.shared.motion.replay_gif import font, save_gif
from environments.shared.review_media import keep_ramps, site_checkout

from .audit import bank_angle, level_wings
from .env import DECISION_S, GlideEnv
from .glide import DURATION_S, MODEL_PATH, motion

INK, TEXT, GOLD = "#16292e", "#f4f3e9", "#f1b268"
SPECIES = "quetzalcoatlus_northropi"
FPS = 24


def photograph(model, renderer, data, view, offset):
    camera = mujoco.MjvCamera()
    camera.lookat[:] = data.body("torso").xpos + offset
    camera.azimuth, camera.elevation, camera.distance = view
    camera.orthographic = model.vis.global_.orthographic
    renderer.update_scene(data, camera=camera)
    return Image.fromarray(renderer.render())


def poster_views(model, still, detail):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, width=1600, height=840) as renderer:
        keep_ramps(renderer)
        if detail:
            head = photograph(model, renderer, data, (103, -5, 1.87), [2.78, -0.05, 0.32])
            head.resize((1400, 735), Image.Resampling.LANCZOS).crop((0, 2, 1400, 732)).save(detail, quality=95)
        if still:
            _, poses = motion(model)
            data.qpos[:] = poses[round(1.5 * FPS)]
            mujoco.mj_forward(model, data)
            photograph(model, renderer, data, (137, -34, 7.45), [-0.1, -0.85, -0.28]).save(still, quality=95)


def glide_frames(model, fps, width):
    times, poses = motion(model, fps)
    data = mujoco.MjData(model)
    scale = width / 800
    height = round(420 * scale)
    with mujoco.Renderer(model, width=1600, height=840) as renderer:
        keep_ramps(renderer)
        for t, pose in zip(times[:-1], poses[:-1], strict=True):
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            fraction = t / DURATION_S
            view = (115 + 49 * fraction, -25 - 12 * fraction, 8.7)
            photo = photograph(model, renderer, data, view, [-0.1, -0.85, -0.28])
            frame = Image.new("RGB", (width, height + round(65 * scale)), INK)
            frame.paste(photo.resize((width, height), Image.Resampling.LANCZOS))
            draw = ImageDraw.Draw(frame)
            draw.text((22 * scale, 18 * scale), "Quetzalcoatlus northropi", fill=INK, font=font(round(21 * scale)))
            draw.text((778 * scale, 24 * scale), "Scripted glide", anchor="rt", fill=INK, font=font(round(16 * scale)))
            x, _, z = data.body("torso").subtree_com
            draw.line((0, height, round(width * fraction), height), fill=GOLD, width=round(4 * scale))
            for left, value in ((22, f"{t:.2f} s"), (210, f"Forward   {x:.2f} m"), (520, f"Altitude   {z:.2f} m")):
                draw.text((left * scale, 440 * scale), value, fill=TEXT, font=font(round(18 * scale)))
            yield frame


def bank_poses(env, feedback):
    """Interpolate the actual 20 Hz control samples to the video clock."""
    obs, _ = env.reset(seed=0, options={"bank_deg": 5.0})
    poses = [env.data.qpos.copy()]
    for _ in range(round(DURATION_S / DECISION_S)):
        obs, _, terminated, _, _ = env.step(level_wings(obs) if feedback else np.zeros(2))
        if terminated:
            raise RuntimeError("The banked glide ended early")
        poses.append(env.data.qpos.copy())
    velocity = np.empty(env.model.nv)
    for frame in range(round(DURATION_S * FPS)):
        t = frame / FPS
        i = int(t / DECISION_S)
        pose = poses[i].copy()
        mujoco.mj_differentiatePos(env.model, velocity, DECISION_S, poses[i], poses[i + 1])
        mujoco.mj_integratePos(env.model, pose, velocity, t - i * DECISION_S)
        yield pose


def bank_frames(model):
    """Track forward and vertical travel only so both paths share the same lateral scale."""
    data = mujoco.MjData(model)
    model.vis.global_.orthographic = True
    model.vis.global_.fovy = 4  # A 288 px strip shows 4 m vertically and 1280 / 72 m across.
    with GlideEnv() as env, mujoco.Renderer(model, width=1280, height=288) as renderer:
        keep_ramps(renderer)
        trials = [list(bank_poses(env, feedback)) for feedback in (False, True)]
        for index, pair in enumerate(zip(*trials, strict=True)):
            frame = Image.new("RGB", (1280, 720), INK)
            draw = ImageDraw.Draw(frame)
            for row, (label, pose) in enumerate(zip(("Fixed targets", "Feedback"), pair, strict=True)):
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
                y = data.body("torso").subtree_com[1]
                top = 360 * row
                # A rear view looking along +X puts positive Y at screen left.
                photo = photograph(model, renderer, data, (0, -28, 15), [0.65, -2.5 - pose[1], 0])
                frame.paste(photo, (0, top + 72))
                draw.text((28, top + 17), label, font=font(30), fill=GOLD)
                draw.text((366, top + 17), f"Bank   {degrees(bank_angle(pose[3:])):+.2f}°", font=font(28), fill=TEXT)
                draw.text((722, top + 17), f"Drift   {abs(y):.2f} m", font=font(28), fill=TEXT)
                draw.text((1248, top + 24), f"{index / FPS:.2f} s", anchor="rt", font=font(24), fill=TEXT)
                x0, x = 640 - 72 * 2.5, 640 - 72 * (2.5 + y)
                draw.line((x0, top + 72, x0, top + 105), INK, width=3)
                draw.line((x0, top + 320, x0, top + 360), INK, width=3)
                draw.line((x0, top + 337, x, top + 337), INK, width=3)
                draw.ellipse((x - 7, top + 330, x + 7, top + 344), fill=GOLD, outline=INK, width=2)
            yield frame


def encode(frames, path, poster, size, poster_index):
    command = [
        os.environ.get("FFMPEG", "ffmpeg"),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        size,
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin:
            for i, frame in enumerate(frames):
                if i == poster_index:
                    frame.save(poster, quality=95)
                encoder.stdin.write(frame.tobytes())
        if encoder.wait():
            raise RuntimeError(f"FFmpeg failed to encode {path}")


def overhead(model):
    """An orthographic reference at 125 px/m for both the review and the site's interactive panels."""
    model.vis.global_.orthographic = True
    model.vis.global_.fovy = 7.4
    model.vis.global_.offheight = 925
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, width=1450, height=925) as renderer:
        return photograph(model, renderer, data, (0, -90, 13), [0.8, 0, 0])


def anatomy_plate(model, destination):
    """Show the sculpt at rest, with the force panel on just the right side for comparison."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, width=1600, height=840) as renderer:
        portrait = photograph(model, renderer, data, (103, -5, 1.87), [2.78, -0.05, 0.32])
    page = overhead(model)
    page.paste(portrait.resize((460, 242), Image.Resampling.LANCZOS), (920, 44))
    draw = ImageDraw.Draw(page, "RGBA")
    accent = "#226653"
    draw.text((60, 50), "Quetzalcoatlus northropi", fill=INK, font=font(42))
    draw.text((62, 114), "WINGS EXTENDED    /    DORSAL VIEW", fill=accent, font=font(22))
    draw.text((920, 298), "Reconstructed head and crest", fill=INK, font=font(23))
    draw.line((65, 205, 190, 205), fill=INK, width=5)
    draw.text((208, 190), "1 m", fill=INK, font=font(22))

    def label(text, origin, bend, tip):
        draw.text(origin, text, font=font(23), fill=INK)
        draw.line((origin[0], origin[1] + 34, *bend, *tip), fill=INK, width=2)
        x, y = tip
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=GOLD, outline=INK, width=2)

    label("Fourth finger", (115, 340), (220, 374), (265, 530))
    label("Wrist", (483, 392), (523, 426), (545, 526))
    label("Elbow", (495, 755), (566, 789), (638, 588))
    label("Trailing edge", (150, 700), (310, 734), (335, 605))

    def pixel(x, y):
        return round(725 - 125 * y), round(462.5 - 125 * (x - 0.8))

    panel = [pixel(x, y) for x, y in ((0.35, -0.2), (0.025, -5), (-0.075, -5), (-1.05, -0.2))]
    draw.polygon(panel, fill=(254, 219, 124, 68), outline=INK, width=3)
    site = data.site("r_center").xpos
    label("Centre of pressure", (943, 368), (992, 402), pixel(site[0], site[1]))
    draw.text((920, 747), "3.60 m² per panel", fill=accent, font=font(26))
    draw.text((920, 790), "The outline shows the area used", fill=INK, font=font(22))
    draw.text((920, 822), "to calculate lift and drag.", fill=INK, font=font(22))
    draw.line((100, 888, 1350, 888), fill=accent, width=2)
    for x in (100, 1350):
        draw.line((x, 878, x, 898), fill=accent, width=3)
    draw.rectangle((615, 867, 835, 910), fill=page.getpixel((0, 0)))
    draw.text((725, 888), "10.00 m span", anchor="mm", fill=accent, font=font(24))
    page.save(destination, quality=95)


def website(model, site):
    with TemporaryDirectory(dir=site) as tmp:
        stage = Path(tmp)
        poster_views(model, stage / f"{SPECIES}-glide.webp", stage / f"{SPECIES}-detail.webp")
        for label, frames, size, index in (
            ("reference_glide", glide_frames(model, FPS, 1280), "1280x776", 36),
            ("bank_recovery", bank_frames(model), "1280x720", 84),
        ):
            stem = f"{SPECIES}_anatomical_{label}"
            encode(frames, stage / f"{stem}.mp4", stage / f"{stem}.jpg", size, index)

        overhead(model).save(stage / f"{SPECIES}-wings.webp", quality=94)
        for path in stage.iterdir():
            folder = {".mp4": "videos", ".jpg": "img/posters", ".webp": "img/animals"}[path.suffix]
            path.replace(site / "static" / folder / path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="animated GIF")
    parser.add_argument("--still", type=Path, help="still of the glide at 1.5 seconds")
    parser.add_argument("--skin", type=Path, help="optional Blender export folder containing skin.json")
    parser.add_argument("--plate", type=Path, help="labeled dorsal view for the anatomy review")
    parser.add_argument("--site", type=Path, help="website checkout for both videos, posters and anatomical views")
    args = parser.parse_args()
    if not any((args.output, args.still, args.site, args.plate)):
        parser.error("provide --output, --still, --plate or --site")
    if args.skin:
        model = load_model_with_skin(ModelId(SPECIES, "anatomical"), args.skin.resolve(), model_path=MODEL_PATH)
    else:
        model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    if args.still:
        poster_views(model, args.still, None)
    if args.output:
        save_gif(args.output, list(glide_frames(model, 20, 800)), interval_ms=50, colors=(INK, TEXT, GOLD))
    if args.site:
        website(model, site_checkout(args.site))
    if args.plate:
        model.vis.global_.orthographic = False
        model.vis.global_.fovy = 45
        anatomy_plate(model, args.plate)


if __name__ == "__main__":
    main()
