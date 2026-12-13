# Unitree G1 walking with PPO in MuJoCo

The Unitree G1 (MuJoCo Menagerie model) learns to walk, steer, stop and turn in place with PPO, and can be driven from the keyboard while it runs.

![G1 demo](results/g1_demo.gif)

## How it works

I first built the whole pipeline on my own simpler humanoid, one skill at a time: standing under random pushes, walking at 0.5 m/s, following speed and turn-rate commands, stopping, then turning in place. Each stage starts from the previous policy, with the new inputs initialised to zero weights so the robot behaves exactly as before on step 1.

The policy does not output joint targets from scratch. It adds a correction on top of a hand-written sine gait, which made walking much easier to learn and avoided the "drag one foot" gait that pure reward shaping kept converging to. Turning is helped by a small PI loop on the measured yaw rate, which runs only when driving, not during training.

For the G1, `download_g1.py` locks 11 joints (waist, wrist, shoulder yaw) so it has the same 18 actuators as my robot, and the joint order is remapped so the old policy can be used as a starting point. The G1 then trains in two stages: walking only (5 M steps), then the full set of commands (8 M steps).

![Standing policy training](results/training_stand.png)

## Results (G1)

| Test | Result |
| --- | --- |
| Walk straight for 60 s (~28 m) | no falls in 3/3 runs, ~1.3 m sideways drift |
| Stand, stop, turn around, rotate in place, mixed sequence | no falls in 6 runs each |
| Body yaw oscillation while walking | 62 → 5 °/s |
| Side-to-side sway | 29 → 10 °/s |
| Stance foot slip | 0.31 → 0.04 m/s |

The last three rows are before and after adding penalties on body sway, foot slip and action jerk, plus a low-pass filter on the actions. The penalties alone changed almost nothing; the gait only became smooth after also adding the filter and limiting how much the policy can move the arms.

The steps still look a bit mechanical because the policy stays close to the sine gait.

## Running it

```bash
cd code
python -m venv .venv && source .venv/bin/activate
pip install mujoco gymnasium stable-baselines3 torch

python download_g1.py     # once, needs internet
python g1.py xem          # load the trained policy and drive
```

Keys: `Space` stop, `↑` walk straight (press again to go faster), `↓` turn 180° in place, `←`/`→` steer or rotate in place.

`python g1.py 1` and `python g1.py 2` run the two training stages (about 5 h on 4 CPU cores). Stage 1 starts from the turn-in-place policy of my own robot, which is not included here.

## Files

- `g1.py`: G1 environment, training and keyboard control
- `download_g1.py`: downloads the G1 model and builds `g1_model.xml`
- `stand.py`, `walk.py`, `steer.py`, `stop_turn.py`, `turn_in_place.py`: the environments the G1 version is built on (rewards, reference gait, PI turn controller, keyboard input)
- `ppo_g1.zip`, `chuan_hoa_g1.pkl`: trained policy and observation normalisation

Nguyen Duc Thinh
