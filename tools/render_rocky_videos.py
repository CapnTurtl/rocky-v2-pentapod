"""Render the Rocky V2 checkpoint progression and final parallel-environment view.

The script uses the real MuJoCo environment and saved actor checkpoints. Each
video frame advances exactly one 20 ms environment step, so 50 fps playback is
simulation time at 1x speed.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Iterator


TASK_ID = "Mjlab-Velocity-Flat-Rocky-V2"
DEFAULT_STAGES = (0, 4000, 9000, 14050, 24150, 28799)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mjlab-root", type=Path, required=True)
  parser.add_argument("--checkpoint-root", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, default=Path("media"))
  parser.add_argument("--final-iteration", type=int, default=28799)
  parser.add_argument("--stages", type=int, nargs="+", default=list(DEFAULT_STAGES))
  parser.add_argument("--num-envs", type=int, default=128)
  parser.add_argument("--visible-envs", type=int, default=9,
                      help="Nearby robots shown in the camera (simulation still uses --num-envs).")
  parser.add_argument("--fps", type=int, default=50)
  parser.add_argument("--width", type=int, default=1920)
  parser.add_argument("--height", type=int, default=1080)
  parser.add_argument("--warmup-steps", type=int, default=50)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--preview-only", action="store_true")
  return parser.parse_args()


def find_checkpoint(root: Path, iteration: int) -> Path:
  matches = list(root.rglob(f"model_{iteration}.pt"))
  if not matches:
    raise FileNotFoundError(f"No model_{iteration}.pt below {root}")
  return max(matches, key=lambda path: path.stat().st_mtime)


def make_caption(frame, text: str, font):
  import numpy as np
  from PIL import Image, ImageDraw

  image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
  draw = ImageDraw.Draw(image, "RGBA")
  x, y = 42, 38
  box_width = min(image.width - 84, max(610, int(draw.textlength(text, font=font)) + 52))
  draw.rounded_rectangle(
    (x, y, x + box_width, y + 78), radius=12, fill=(5, 12, 20, 190)
  )
  draw.text((x + 24, y + 16), text, font=font, fill=(248, 250, 252, 255))
  return np.asarray(image)


def build_runtime(args: argparse.Namespace):
  sys.path.insert(0, str(args.mjlab_root / "src"))

  import torch
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.utils.torch import configure_torch_backends
  from mjlab.viewer.viewer_config import ViewerConfig

  configure_torch_backends()
  env_cfg = load_env_cfg(TASK_ID, play=True)
  agent_cfg = load_rl_cfg(TASK_ID)
  env_cfg.seed = 42
  env_cfg.scene.num_envs = args.num_envs
  visible_envs = min(max(1, args.visible_envs), args.num_envs)
  env_cfg.viewer.env_idx = 0
  env_cfg.viewer.max_extra_envs = visible_envs - 1
  env_cfg.viewer.width = args.width
  env_cfg.viewer.height = args.height
  env_cfg.viewer.origin_type = ViewerConfig.OriginType.ASSET_ROOT
  env_cfg.viewer.entity_name = "robot"
  env_cfg.viewer.distance = 1.4
  env_cfg.viewer.elevation = -34.0
  env_cfg.viewer.azimuth = 135.0
  env_cfg.commands["twist"].ranges.lin_vel_x = (0.12, 0.12)
  env_cfg.commands["twist"].ranges.lin_vel_y = (0.0, 0.0)
  env_cfg.commands["twist"].ranges.ang_vel_z = (0.0, 0.0)
  env_cfg.commands["twist"].rel_standing_envs = 0.0

  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode="rgb_array")
  vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
  runner = runner_cls(vec_env, asdict(agent_cfg), device=args.device)
  return torch, env, vec_env, runner


def reset_and_warmup(torch, env, vec_env, policy, seed: int, warmup_steps: int):
  vec_env.seed(seed)
  obs, _ = vec_env.reset()
  with torch.inference_mode():
    for _ in range(warmup_steps):
      result = vec_env.step(policy(obs))
      obs = result[0]
  return obs


def render_frames(
  torch,
  env,
  vec_env,
  policy,
  obs,
  frame_count: int,
  caption: str,
  font,
  preview_frames: list,
) -> Iterator:
  for frame_index in range(frame_count):
    with torch.inference_mode():
      result = vec_env.step(policy(obs))
      obs = result[0]
    frame = env.render()
    if frame_index == 0:
      preview_frames.append(frame.copy())
    yield make_caption(frame, caption, font)


def write_video(path: Path, frames: Iterator, fps: int) -> None:
  import mediapy as media

  path.parent.mkdir(parents=True, exist_ok=True)
  media.write_video(path, frames, fps=fps, codec="h264", crf=19, ffmpeg_args="-preset medium")
  print(f"Wrote {path}")


def write_contact_sheet(frames: list, labels: list[str], path: Path) -> None:
  import numpy as np
  from PIL import Image, ImageDraw, ImageFont

  tile_w, tile_h = 640, 360
  sheet = Image.new("RGB", (tile_w * 3, tile_h * 2), (8, 13, 20))
  try:
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 26)
  except OSError:
    font = ImageFont.load_default()
  for index, (frame, label) in enumerate(zip(frames, labels, strict=True)):
    tile = Image.fromarray(np.asarray(frame, dtype=np.uint8)).resize(
      (tile_w, tile_h), Image.Resampling.LANCZOS
    )
    x = (index % 3) * tile_w
    y = (index // 3) * tile_h
    sheet.paste(tile, (x, y))
    draw = ImageDraw.Draw(sheet, "RGBA")
    draw.rounded_rectangle(
      (x + 18, y + 18, x + 270, y + 60), radius=8, fill=(5, 12, 20, 190)
    )
    draw.text((x + 32, y + 25), label, font=font, fill=(248, 250, 252, 255))
  path.parent.mkdir(parents=True, exist_ok=True)
  sheet.save(path, quality=92, optimize=True)
  print(f"Wrote {path}")


def main() -> None:
  args = parse_args()
  args.output_dir = args.output_dir.resolve()
  args.checkpoint_root = args.checkpoint_root.resolve()
  args.mjlab_root = args.mjlab_root.resolve()
  args.output_dir.mkdir(parents=True, exist_ok=True)

  stage_paths = [(step, find_checkpoint(args.checkpoint_root, step)) for step in args.stages]
  final_path = find_checkpoint(args.checkpoint_root, args.final_iteration)
  for step, path in stage_paths:
    print(f"Stage {step}: {path}")
  print(f"Final: {final_path}")

  from PIL import ImageFont

  try:
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 36)
  except OSError:
    font = ImageFont.load_default()

  torch, env, vec_env, runner = build_runtime(args)
  poster_frames: list = []
  stage_labels = [f"Iteration {step}" for step, _ in stage_paths]
  try:
    for step, checkpoint in stage_paths:
      runner.load(str(checkpoint), load_cfg={"actor": True}, strict=False, map_location=args.device)
      policy = runner.get_inference_policy(device=args.device)
      obs = reset_and_warmup(torch, env, vec_env, policy, 42, args.warmup_steps)
      frame = env.render()
      poster_frames.append(frame.copy())
      if args.preview_only:
        from PIL import Image
        Image.fromarray(frame).save(args.output_dir / "rocky-v2-128-env-preview.jpg", quality=92)
        print("Preview saved; full videos were not rendered.")
        return

    if not args.preview_only:
      progress_path = args.output_dir / f"rocky-v2-progress-iteration-0-to-{args.final_iteration}.mp4"

      def progress_frames() -> Iterator:
        for (step, checkpoint), first_frame in zip(stage_paths, poster_frames, strict=True):
          runner.load(str(checkpoint), load_cfg={"actor": True}, strict=False, map_location=args.device)
          policy = runner.get_inference_policy(device=args.device)
          obs = reset_and_warmup(torch, env, vec_env, policy, 42, args.warmup_steps)
          yield make_caption(
            first_frame,
            f"Iteration {step} | 128 simulated | close-up view | MuJoCo",
            font,
          )
          yield from render_frames(
            torch, env, vec_env, policy, obs, args.fps * 5 - 1,
            f"Iteration {step} | 128 simulated | close-up view | MuJoCo", font, [],
          )

      write_video(progress_path, progress_frames(), args.fps)
      write_contact_sheet(
        poster_frames,
        stage_labels,
        args.output_dir / f"rocky-v2-progress-iteration-0-to-{args.final_iteration}.jpg",
      )

      runner.load(str(final_path), load_cfg={"actor": True}, strict=False, map_location=args.device)
      policy = runner.get_inference_policy(device=args.device)
      obs = reset_and_warmup(torch, env, vec_env, policy, 42, args.warmup_steps)
      final_path_out = args.output_dir / f"rocky-v2-128-robots-final-iteration-{args.final_iteration}.mp4"
      write_video(
        final_path_out,
        render_frames(
          torch, env, vec_env, policy, obs, args.fps * 10,
          f"Iteration {args.final_iteration} | 128 simulated | close-up view | MuJoCo 1x", font, [],
        ),
        args.fps,
      )
  finally:
    vec_env.close()


if __name__ == "__main__":
  main()
