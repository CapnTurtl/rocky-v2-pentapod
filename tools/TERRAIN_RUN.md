# Repeating terrain run

The January 1 run continued full checkpoint 770 for three hours and finished cleanly at 3029. Checkpoint numbering includes the inherited 770 iterations. The actor uses 78 observations and produces 15 joint targets. No manipulation training was included.

The bundled `policies/rocky-terrain-3029-full.pt` contains actor, critic and optimizer state. `rocky-terrain-3029.pt` is for playback only. Both load with PyTorch's `weights_only=True` option.

`rocky_endless_terrain.py` registers the repeating five-terrain task. `view_endless.py` runs the actual policy in native MuJoCo. `test_endless_native.py` checks periodic terrain geometry and short rollouts, writing a JSON result. These short checks do not certify long-term stability or physical hardware performance.

## Resume training

Install the mjlab overlay using the main README. Put a copy of the full checkpoint at `tools/logs/rocky_v2_endless/resume/model_3029.pt`, then set the `ROCKY_SEED` environment variable to its absolute path. Run `tools/train_endless.py` through that mjlab environment. The seed must be inside this log tree because mjlab resolves resumed runs relative to the experiment directory.

The runner starts a three-hour window when its first iteration completes. Set `ROCKY_NUM_ENVS` to change the default 128 environments. For a new window after a previous run, archive `tools/endless_window.json` and remove `tools/STOP_ENDLESS` first. Creating `tools/STOP_ENDLESS` requests a save and graceful stop at the next iteration boundary.

Checkpoints are saved every 25 iterations and at the deadline using temporary files followed by an atomic rename. Windows progress-file contention is retried and does not abort training. The laptop-specific process supervisor is not included; this script alone does not automatically restart a crashed process.

The terrain tiles repeat every four metres. Recentring retains velocity, orientation, joints and gait phase. Training episodes last 90 seconds; the viewer allows longer continuous walking. The additional lateral-drift penalty has weight -0.5. Ramps are 8 degrees and mats/ridges are 50 mm tall, with a separate wavy surface.
