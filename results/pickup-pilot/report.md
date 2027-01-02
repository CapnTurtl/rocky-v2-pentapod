# Stationary pickup pilot

Parent checkpoint 15,152 · 2289 successful control steps

Each test uses a new random seed and the same eight object setups. The baseline includes the same IK and safeguards. Only the extra learned correction differs. No retries during evaluation.

| Object | Baseline hold (s) | Refined hold (s) |
|---|---:|---:|
| box | 3.98 | 3.98 |
| sphere | 0.00 | 0.00 |
| cylinder | 0.00 | 0.00 |
| pad | 0.00 | 0.00 |
| bar | 0.00 | 0.00 |
| tiny ball | 0.00 | 0.00 |
| tray | 4.08 | 4.08 |
| large box | 4.48 | 4.48 |

Successful trials out of eight — baseline 3, refined 3.

Success requires the object to remain at least 3 cm above its starting height with a confirmed grip for the last 3 seconds. Small sample. No automatic deployment.
