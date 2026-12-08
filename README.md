## Preview

![Unitree G1 Handshake](media/handshake_overview.png)

# Unitree G1 Handshake

MuJoCo simulation of a bilateral handshake between two Unitree G1 robots.

## Motion

- G1-A holds its right hand in a fixed handshake pose.
- G1-B starts with its right arm lowered.
- PPO controls the approach phase.
- Hold and return are deterministic scripted phases, not learned by PPO.
- G1-B returns its right arm to its initial pose.

## Requirements

Tested locally with Python 3.10:

- NumPy 1.26.4
- MuJoCo 3.3.7
- Stable-Baselines3 2.3.2
- PyTorch 2.2.2
- Gymnasium 0.29.1

Install:

    python3.10 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt

## Run

On macOS:

    mjpython run_handshake.py

The launcher loads:

    models/g1b_policy_stage2_final_757904_export.npz

## Simulation result

The recorded standalone MuJoCo test completed the approach, contact hold, and return phases. The environment reported success=True and a return error of approximately 0.01165 radians.

This is a simulation result, not a physical robot test.

## Third-party assets

The required G1 STL meshes are from Unitree Robotics:
https://github.com/unitreerobotics/unitree_ros

Source commit: de7f712acbe0b9dde77ca4e1c35183396c2a9b82

The included Unitree assets are distributed under the BSD 3-Clause License. See THIRD_PARTY_LICENSES/UNITREE_BSD-3-Clause.txt.

The license for the original project code has not yet been assigned.
