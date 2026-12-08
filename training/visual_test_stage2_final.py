import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import time
import numpy as np
import mujoco
import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn
from envs import G1BHandshakeEnv

WEIGHTS_PATH = str(Path(__file__).resolve().parents[1] / "models/g1b_policy_stage2_final_757904_export.npz")

env = G1BHandshakeEnv(render_mode="human", curriculum_stage=2)

try:
    policy = ActorCriticPolicy(
        observation_space=env.observation_space,
        action_space=env.action_space,
        lr_schedule=lambda _: 3e-4,
        net_arch=dict(pi=[64, 64], vf=[64, 64]),
        activation_fn=nn.Tanh,
    )

    weights = np.load(WEIGHTS_PATH)
    state_dict = {
        key: torch.from_numpy(weights[key].copy())
        for key in weights.files
    }

    policy.load_state_dict(state_dict, strict=True)
    policy.set_training_mode(False)

    print("POLICY LOADED")
    print("Tensors:", len(state_dict))
    print("Parameters:", sum(x.numel() for x in policy.parameters()))

    obs, info = env.reset()
    env.render()

    print("\n========== VISUAL HANDSHAKE TEST ==========")

    previous_state = None
    for step in range(600):
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        env.render()
        time.sleep(0.02)

        home_error = float(np.linalg.norm(
            env.data.qpos[env.qpos_ids] - env.home
        ))
        palm_state = env._palm_state()
        opposition = float(palm_state[3])
        orientation_error = float(palm_state[4])
        phase = info.get("phase", "?")
        contact = info.get("physical_contact", False)
        reached = info.get("handshake_reached", False)

        state = (phase, contact, reached)
        if step % 10 == 0 or state != previous_state:
            print(
                f"step={step:3d} | "
                f"phase={phase} | "
                f"home_error={home_error:.4f} | "
                f"distance={info.get('surface_distance', float('nan')):.4f} | "
                f"opposition={opposition:.4f} | "
                f"orientation={orientation_error:.4f} | "
                f"contact={contact} | "
                f"reached={reached} | "
                f"hold_count={env.hold_count} | "
                f"approach_steps={env.approach_steps}"
            )
        previous_state = state

        if terminated or truncated:
            print("\nEPISODE FINISHED")
            print("Info:", info)

            actual = env.data.qpos[env.qpos_ids].copy()
            home = env.home.copy()
            error_deg = np.degrees(actual - home)

            print("\n===== FINAL HOME ERROR =====")
            for name, current, target, error in zip(
                env.ARM_JOINTS, actual, home, error_deg
            ):
                print(
                    f"{name}: actual={np.degrees(current):+.2f} deg | "
                    f"home={np.degrees(target):+.2f} deg | "
                    f"error={error:+.2f} deg"
                )

            print("TOTAL ERROR:", np.linalg.norm(actual - home), "rad")
            print("RETURN STABLE COUNT:", env.return_stable_count)

            print("\\n===== ACTIVE MUJOCO CONTACTS =====")
            print("ncon:", env.data.ncon)
            for i in range(env.data.ncon):
                contact = env.data.contact[i]
                ids = (int(contact.geom1), int(contact.geom2))
                details = []
                for gid in ids:
                    gname = mujoco.mj_id2name(
                        env.model, mujoco.mjtObj.mjOBJ_GEOM, gid
                    )
                    bid = int(env.model.geom_bodyid[gid])
                    bname = mujoco.mj_id2name(
                        env.model, mujoco.mjtObj.mjOBJ_BODY, bid
                    )
                    details.append(
                        f"geom_id={gid} name={gname!r} "
                        f"body_id={bid} body={bname!r}"
                    )
                force = np.zeros(6, dtype=np.float64)
                mujoco.mj_contactForce(env.model, env.data, i, force)
                print(
                    f"contact {i}: {details[0]} <-> {details[1]} | "
                    f"dist={contact.dist:+.6f} m | "
                    f"normal_force={force[0]:.4f} N"
                )

            print("\\n===== FINAL ACTUATOR / CONSTRAINT FORCES =====")
            for name, dof, aid in zip(
                env.ARM_JOINTS,
                env.dof_ids,
                env.actuator_ids,
            ):
                print(
                    f"{name}: "
                    f"actuator_force={env.data.actuator_force[aid]:+.3f} Nm | "
                    f"qfrc_actuator={env.data.qfrc_actuator[dof]:+.3f} Nm | "
                    f"qfrc_constraint={env.data.qfrc_constraint[dof]:+.3f} Nm"
                )
            break

    input("\nНажми Enter для закрытия Viewer...")

finally:
    env.close()
