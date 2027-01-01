from pathlib import Path
import json
import imageio_ffmpeg
import mujoco
from PIL import Image, ImageDraw, ImageFont
from whole_body_pick_place_rl import PickPlace
import numpy as np
from train_residual_es import features

run = PickPlace('sphere')
run.reset()
checkpoint = np.load(Path(__file__).resolve().parents[2] / 'policies' / 'gripper_residual_snapshot.npz')
weights = checkpoint['weights']
original_step = run.env.step
def apply(base):
    delta = np.tanh(weights @ features(run, 0))
    action = base.copy()
    action[3:6] += .10 * delta[:3]
    action[15] = np.clip(action[15] + .2 * delta[3], -1, 1)
    return original_step(action)
run.env.step = apply

run.m.vis.global_.offwidth = 960
run.m.vis.global_.offheight = 720
renderer = mujoco.Renderer(run.m, height=720, width=960)
cam = mujoco.MjvCamera()
mujoco.mjv_defaultCamera(cam)
cam.lookat[:] = [0, -0.12, 0.16]
cam.distance = 1
cam.azimuth = 110
cam.elevation = -30
out = Path(__file__).resolve().parents[2] / "media" / "residual_es_sphere_snapshot.mp4"
out.parent.mkdir(parents=True, exist_ok=True)
font = ImageFont.truetype("arial.ttf", 24)
writer = imageio_ffmpeg.write_frames(str(out), (960, 720), fps=25, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p")
writer.send(None)
steps = 0
try:
	while not run.finished and steps < 2000:
		run.step()
		steps += 1
		if steps % 2 == 0:
			renderer.update_scene(run.d, camera=cam)
			image = Image.fromarray(renderer.render())
			draw = ImageDraw.Draw(image)
			draw.rectangle((10, 10, 575, 80), fill=(0, 0, 0))
			draw.text((20, 16), "ES residual + scripted IK (sphere) - faster test", fill="white", font=font)
			draw.text((20, 47), f"Phase: {run.phase}   Sim time: {run.d.time:.1f} s", fill="white", font=font)
			writer.send(image.tobytes())
finally:
	writer.close()
	renderer.close()
print(json.dumps(run.report(), indent=2), flush=True)
print(f"Video: {out}", flush=True)
