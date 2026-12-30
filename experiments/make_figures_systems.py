"""Two figures of the systems, written to paper/figures.

    python experiments/make_figures_systems.py [robot] [wind]

fig_robot.png  HalfCheetah: a fault stream of experiments/halfcheetah.py (seed 6,
               first stream of the first motor) next to its healthy twin, the
               one-step predictions of the healthy model, and the gates.
fig_wind.png   Wind tunnel: two recorded sensors around a change of the hatch, and
               the alarms of every gate on all recordings (stored results).

Models are read from CAIRN_CACHE when it is set and trained otherwise.
"""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")          # offscreen rendering
os.environ.setdefault("OMP_NUM_THREADS", "2")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "paper", "figures")
RESULTS = os.path.join(ROOT, "results")

import gymnasium as gym  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import experiments.halfcheetah as HC  # noqa: E402
from cairn.envs import mujoco_fault as H  # noqa: E402
from cairn.envs import wind_tunnel as W  # noqa: E402
from cairn.egate_mixture import run_gate  # noqa: E402
from cairn.monitor import Monitor  # noqa: E402
from cairn.nominal_band import fit_band  # noqa: E402
from cairn.quantile import MEDIAN_IDX  # noqa: E402
from cairn.temporal import _topo_order, make_windows  # noqa: E402
from experiments.halfcheetah import build as hc_build  # noqa: E402
from experiments.halfcheetah import cached  # noqa: E402

# Palette: light-mode categorical slot 1 and neutral greys.
BLUE, INK, INK2, GRID, LIGHT = "#257de0", "#191919", "#666666", "#e7e7e7", \
    "#c2c2c2"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 7, "text.color": INK,
    "axes.labelcolor": INK2, "axes.edgecolor": LIGHT,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
})

# Clipping window for log wealth / log(1/delta).  Wealth can grow by orders of
# magnitude once a gate alarms, so the panel shows [LO, HI] and the curves
# leave the panel at its edges; values are not altered.
WEALTH_LO, WEALTH_HI = -1.5, 4.0


# ---------------------------------------------------------------- robot ---
SEED, EP_FAULT, FAULT, GAIN, START, STRIP = 6, 500, 0, 0.3, 200, 20
FRAMES = (0, 5, 10, 15, 20)
JOINT = slice(2, 8)                          # obs[2:8] = the 6 joint angles
VX = H.STATE.index("vx")
IMG_W, IMG_H = 800, 600
CROP_W, CROP_H, CROP_X, CROP_Y = 460, 320, 168, 122
CAM = dict(distance=3.3, azimuth=90.0, elevation=-8.0, z=0.55)
GHOST = 0.35                                 # opacity of the ghost overlay
DRIVEN = H.VEL[FAULT]                        # obs index of the driven velocity
N_REPLAY = START + STRIP + 1                 # 221 steps: strip + predictions


def replay(seed, n, fault=None):
    """The rollout of mujoco_fault.rollout, step by step, keeping the qpos of
    every step.  The gear change happens at step START, as in the experiment.
    Checked against H.rollout."""
    env = gym.make("HalfCheetah-v5", max_episode_steps=n + 1).unwrapped
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    gear0 = env.model.actuator_gear.copy()
    u = np.zeros(6)
    z, a, qpos = [obs], [], [env.data.qpos.copy()]
    for t in range(n):
        if fault is not None and t == START:
            env.model.actuator_gear[fault, 0] = GAIN * gear0[fault, 0]
        u = 0.7 * u + 0.5 * rng.standard_normal(6)
        act = np.clip(u, -1, 1).astype(np.float32)
        z.append(env.step(act)[0])
        a.append(act)
        qpos.append(env.data.qpos.copy())
    env.close()
    z, a = np.array(z), np.array(a)
    ref = H.rollout(n, seed=seed, fault=fault, gain=GAIN, start=START)
    err = max(np.abs(z - ref["z"]).max(), np.abs(a - ref["a"]).max())
    assert err < 1e-12, f"replay differs from H.rollout by {err}"
    return {"z": z, "a": a, "qpos": np.array(qpos)}


def open_loop(model, z0, acts, x0):
    """Open-loop rollout of the temporal model from a state: each step feeds
    back the model's own medians.  Nodes are filled in the topological order
    of the contemporaneous graph, as the model defines it.  The root x is not
    observed, so it is integrated from predicted vx with the environment step
    dt = 0.05 s (trapezoid rule).  Not drawn; its error is printed."""
    A, _ = model.structure()
    order = _topo_order(A[0])
    dt = 0.05
    prev, xs, states = z0.copy(), [x0], [z0.copy()]
    for a_lag in acts:                       # a[s-1] drives target s
        cur = np.zeros(len(z0))
        for i in order:
            x = np.concatenate([cur, prev, a_lag])[None]
            cur[i] = model.predict(torch.tensor(x, dtype=torch.float32))[
                0, i, MEDIAN_IDX].item()
        xs.append(xs[-1] + dt * 0.5 * (prev[VX] + cur[VX]))
        states.append(cur.copy())
        prev = cur
    return np.array(states), np.array(xs)


def joint_rms(obs, ref):
    return float(np.sqrt(np.mean((obs[JOINT] - ref[JOINT]) ** 2)))


def to_qpos(root_x, obs):
    return np.concatenate([[root_x], obs[:8]])


def render_frames(model, qposes, looks):
    """One frame per qpos, all with the same camera that follows the lookat x.
    Print style: no sky, shadows or reflections; flat light-grey floor; pixels
    with no geometry (segmentation id -1) are white."""
    model.vis.global_.offwidth, model.vis.global_.offheight = IMG_W, IMG_H
    model.geom_matid[0] = -1
    model.geom_rgba[0] = [0.80, 0.80, 0.80, 1.0]
    renderer = mujoco.Renderer(model, IMG_H, IMG_W)
    frames = []
    for qpos, lx in zip(qposes, looks):
        data = mujoco.MjData(model)
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [lx, 0.0, CAM["z"]]
        cam.distance, cam.azimuth, cam.elevation = (
            CAM["distance"], CAM["azimuth"], CAM["elevation"])
        renderer.update_scene(data, camera=cam)
        for flag in ("mjRND_SKYBOX", "mjRND_SHADOW", "mjRND_REFLECTION"):
            renderer.scene.flags[getattr(mujoco.mjtRndFlag, flag)] = 0
        rgb = renderer.render().copy()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=cam)
        bg = renderer.render()[..., 0] == -1
        renderer.disable_segmentation_rendering()
        rgb[bg] = 255
        frames.append(rgb)
    renderer.close()
    return frames


def crop(img):
    """The same window in every frame; it holds the robot at all five steps."""
    return img[CROP_Y:CROP_Y + CROP_H, CROP_X:CROP_X + CROP_W]


def ghost(main, ref):
    return ((1 - GHOST) * main + GHOST * ref).astype(np.uint8)


def inch_axes(fig, W_IN, H_IN, x, y_top, w, h):
    """Axes placed in inches from the top-left corner of the figure."""
    return fig.add_axes([x / W_IN, (H_IN - y_top - h) / H_IN, w / W_IN,
                         h / H_IN])


def gate_path(m):
    """Log wealth / log(1/delta) of all gates on the fault stream, calibrated as
    in halfcheetah.run, and checked against the stored alarm and band."""
    ep = lambda k, **kw: H.rollout(1000, seed=100_000 * (SEED + 1) + k, **kw)
    win = lambda e: make_windows([e], 1)
    ca = make_windows([ep(200 + k) for k in range(5)], 1)
    mon = Monitor(m, ca, SEED)
    tw = [win(ep(300 + k)) for k in range(40)]
    # Ranks are randomized.  The calls below consume the monitor's random numbers
    # in the order of halfcheetah.run, so that the path is the one in the tables.
    mon._raw(ca)
    for w in tw:
        mon._raw(w)
        mon.pits(w)
    ut = [mon.pits(w) for w in tw]
    band = fit_band(ut[:20], ut[20:], HC.FLOOR, HC.DELTA)
    for w in tw:
        mon._raw(w)
    fault = ep(EP_FAULT, fault=FAULT, gain=GAIN, start=START)
    for e in [ep(400 + k) for k in range(6)] + [fault]:
        w = win(e)
        for _ in HC.EPSS:
            mon.pits(w)
        mon._raw(w)
        mon.pits(w)
        mon._raw(w)
        u = mon.pits(w)
    P = run_gate(u, "mixture", delta=HC.DELTA, **band.gate_kwargs())["log_wealth"] \
        / np.log(1 / HC.DELTA)
    alarm = int(np.nonzero(P[:, DRIVEN] >= 1)[0][0]) + 1
    with open(os.path.join(RESULTS, f"halfcheetah_seed{SEED}.json")) as f:
        ref = json.load(f)
    rec = ref["streams"][6]
    assert rec["fault"] == FAULT and rec["alarm"] == alarm, (rec["alarm"], alarm)
    assert np.allclose(band.centre, ref["band"]["centre"])
    others = [(H.STATE[i], int(np.argmax(P[:, i] >= 1)) + 1) for i in range(P.shape[1])
              if i != DRIVEN and (P[:, i] >= 1).any()]
    print("alarm", alarm, "equals the stored one; other gates that alarm:", others)
    return P, alarm


def robot_figure():
    # The fault stream and its healthy twin, replayed with the qpos kept.
    seed = 100_000 * (SEED + 1) + EP_FAULT
    healthy = replay(seed, N_REPLAY)
    fault = replay(seed, N_REPLAY, fault=FAULT)
    same = np.abs(fault["z"][:START + 1] - healthy["z"][:START + 1]).max()
    print("  twin identical up to step %d: max difference %.1e" % (START,
                                                                   same))

    # Model: the cached healthy model, trained as in halfcheetah.run().
    ep = lambda k, **kw: H.rollout(1000, seed=100_000 * (SEED + 1) + k, **kw)
    tr = make_windows([ep(k) for k in range(60)], 1)
    va = make_windows([ep(100 + k) for k in range(5)], 1)
    m = cached(f"hc_cairn_{SEED}_2500", lambda: hc_build(True, tr, va, SEED,
                                                         2500))
    P, alarm = gate_path(m)
    # One-step medians for the healthy robot from its true past and true
    # same-step inputs, as make_windows and predict give them.  Target s is
    # row s-1 of the windows.
    hz = healthy["z"]
    w = make_windows([{"z": hz, "a": healthy["a"],
                       "do_mask": np.zeros((len(healthy["a"]), len(hz[0])))}],
                     1)
    with torch.no_grad():
        q1 = m.predict(w["x"]).numpy()[:, :, MEDIAN_IDX]
    steps = [START + k for k in FRAMES]
    one_step_obs = {t: q1[t - 1] for t in steps}

    # Open loop from the same start, printed only.
    states, _ = open_loop(m, hz[START], healthy["a"][START:START + STRIP],
                          healthy["qpos"][START][0])
    print("open-loop (not drawn), joint RMS from the same start: "
          "5 steps %.4f rad, 20 steps %.4f rad" % (
              joint_rms(states[5], hz[START + 5]),
              joint_rms(states[20], hz[START + 20])))

    print("joint-angle RMS per column (rad, 6 joints)")
    print("  step  row2 faulted vs healthy   row3 one-step vs healthy")
    for k, t in zip(FRAMES, steps):
        r2 = joint_rms(fault["z"][t], hz[t])
        r3 = joint_rms(one_step_obs[t], hz[t])
        print("  %4d  %24.4f  %26.4f" % (k, r2, r3))

    # Film strip: rows are healthy, faulted, one-step prediction (with ghost).
    poses = [[healthy["qpos"][t] for t in steps],
             [fault["qpos"][t] for t in steps],
             [to_qpos(healthy["qpos"][t][0], one_step_obs[t]) for t in steps]]
    looks = [healthy["qpos"][t][0] for t in steps]
    rows = [render_frames(env_model(), p, looks) for p in poses]
    ref = rows[0]
    rows[1] = [ghost(f, r) for f, r in zip(rows[1], ref)]
    rows[2] = [ghost(f, r) for f, r in zip(rows[2], ref)]
    rows = [[crop(f) for f in row] for row in rows]

    # Layout in inches.
    W_IN, LEFT, GAP, TOP, GAP_R = 6.5, 0.95, 0.04, 0.2, 0.05
    col_w = (W_IN - LEFT - GAP_R - 4 * GAP) / 5
    row_h = col_w * CROP_H / CROP_W
    gate_h = 1.35
    H_IN = TOP + 3 * row_h + 2 * GAP + 0.25 + gate_h + 0.5
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=300)
    labels = ["Healthy robot", "Same torques,\none motor weak",
              "World model,\none step ahead"]
    for r in range(3):
        y = TOP + r * (row_h + GAP)
        for c, k in enumerate(FRAMES):
            ax = inch_axes(fig, W_IN, H_IN, LEFT + c * (col_w + GAP), y,
                           col_w, row_h)
            ax.imshow(rows[r][c])
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(f"step {k}", fontsize=7, pad=2)
            if c == 0:
                fig.text(0.01, (H_IN - y - row_h / 2) / H_IN, labels[r],
                         fontsize=7, va="center", ha="left", color=INK)

    # Gate panel: log wealth / log(1/delta) for steps 0-1000 of the stream.
    # P index j is the sample at step j + 1, so the time axis is j + 1.
    gy = TOP + 3 * row_h + 2 * GAP + 0.25
    ax = inch_axes(fig, W_IN, H_IN, LEFT, gy, W_IN - LEFT - 0.15, gate_h)
    t = np.arange(1, P.shape[0] + 1)
    for i in range(P.shape[1]):
        if i != DRIVEN:
            ax.plot(t, P[:, i], color=LIGHT, lw=0.5)
    ax.plot(t, P[:, DRIVEN], color=BLUE, lw=1.3)
    ax.axhline(1.0, color=INK2, lw=0.6, ls="--")
    ax.axvline(START, color=INK2, lw=0.6, ls=":")
    ax.axvline(alarm, color=BLUE, lw=0.6, ls=":")
    ax.set_ylim(WEALTH_LO, WEALTH_HI)
    ax.set_xlim(0, P.shape[0])
    ax.text(P.shape[0] - 8, 1.05, "alarm", fontsize=6.5, color=INK2,
            ha="right", va="bottom")
    ax.text(START - 8, WEALTH_HI - 0.1, "motor weakened", fontsize=6.5,
            color=INK2, ha="right", va="top")
    ax.text(P.shape[0] - 8, WEALTH_HI - 0.1,
            f"velocity of the driven joint, alarm at step {alarm}",
            fontsize=6.5, color=BLUE, ha="right", va="top")
    ax.set_xlabel("Step", fontsize=7)
    ax.set_ylabel("Log wealth\n/ log(1/$\\delta$)", fontsize=6.5)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.5, length=2)
    fig.savefig(os.path.join(OUT, "fig_robot.png"), dpi=300,
                facecolor="white")
    plt.close(fig)


_ENV_MODEL = {}


def env_model():
    """The render model: the healthy simulator's compiled model."""
    if "m" not in _ENV_MODEL:
        _ENV_MODEL["m"] = gym.make("HalfCheetah-v5").unwrapped.model
    return _ENV_MODEL["m"]


# ----------------------------------------------------------------- wind ---
ORANGE = "#f47230"
SENSOR = ["Intake fan speed", "Exhaust fan speed", "Intake fan current",
          "Exhaust fan current", "Upwind pressure", "Downwind pressure",
          "Ambient pressure", "Intake pressure", "Microphone", "Signal 1", "Signal 2"]
PARAM = {"hatch": "hatch", "res_in": "speed res. (in)", "res_out": "speed res. (out)",
         "osr_upwind": "oversampl. (up)", "osr_downwind": "oversampl. (down)",
         "osr_ambient": "oversampl. (amb.)", "osr_intake": "oversampl. (intake)",
         "v_in": "ref. voltage (in)", "v_out": "ref. voltage (out)",
         "v_1": "ref. voltage (s1)", "v_2": "ref. voltage (s2)"}


def wind_figure():
    with open(os.path.join(RESULTS, "wind_multi_L1_seed0.json")) as f:
        res = json.load(f)
    rows = [r for r in res["streams"]]
    order = ["res_in", "res_out", "v_in", "v_out", "osr_upwind", "osr_downwind",
             "osr_ambient", "osr_intake", "v_1", "v_2", "hatch"]
    assert all(len(r["targets"]) <= 1 for r in rows)
    rows.sort(key=lambda r: (order.index(r["targets"][0]) if r["targets"] else 99, r["regime"]))
    test = W.load(res["dst"])
    e0 = test[0]
    e = next(r for r in test if r["targets"] == ["hatch"])
    print("recording", res["dst"], "hatch regime", e["regime"])

    fig = plt.figure(figsize=(6.5, 5.2), dpi=300)
    for k, name in enumerate(("rpm_in", "pressure_downwind")):
        i = W.STATE.index(name)
        ax = fig.add_axes([0.09 + 0.49 * k, 0.78, 0.40, 0.15])
        ax.plot(np.arange(-500, 0), e0["z"][9500:10000, i], color=INK, lw=0.6)
        ax.plot(np.arange(2000), e["z"][:2000, i], color=INK, lw=0.6)
        ax.axvline(0, color=INK2, lw=0.7, ls="--")
        ax.ticklabel_format(useOffset=False)
        ax.set_xlim(-500, 2000)
        ax.set_title(f"{SENSOR[i]} (recorded)", loc="left", fontsize=7.5, pad=3)
        ax.set_xlabel("steps after the hatch was moved", fontsize=7, labelpad=1)
        ax.tick_params(labelsize=6.5, length=2)
    ax = fig.add_axes([0.17, 0.215, 0.815, 0.43])
    hit = wrong = missed = 0
    for c, r in enumerate(rows):
        al = r["det"]["cairn_tuned"]["alarm"]
        for i in range(len(SENSOR)):
            if i in r["shifted"]:
                ax.add_patch(plt.Rectangle((c - .5, i - .5), 1, 1, color="#cfcfcf", lw=0))
            if al[i] is not None and i in r["shifted"]:
                ax.plot(c, i, "o", color=BLUE, ms=4)
            elif al[i] is not None:
                ax.plot(c, i, "x", color=ORANGE, ms=4, mew=1.2)
            hit += al[i] is not None and i in r["shifted"]
            missed += al[i] is None and i in r["shifted"]
            wrong += al[i] is not None and i not in r["shifted"]
    print("streams", len(rows), "without a change", sum(not r["targets"] for r in rows),
          "| changed gates: found", hit, "missed", missed, "| alarms of unchanged gates", wrong)
    ax.set_xlim(-.5, len(rows) - .5)
    ax.set_ylim(len(SENSOR) - .5, -.5)
    ax.set_yticks(range(len(SENSOR)), SENSOR, fontsize=7)
    lab = [PARAM[r["targets"][0]] if r["targets"] else "no change" for r in rows]
    ax.set_xticks(range(len(rows)), lab, rotation=90, fontsize=6)
    ax.set_xticks(np.arange(.5, len(rows) - 1), minor=True)
    ax.set_yticks(np.arange(.5, len(SENSOR) - 1), minor=True)
    ax.grid(which="minor", color=GRID, lw=0.4)
    ax.tick_params(which="both", length=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("what was changed in the recording", fontsize=7)
    h = [plt.Rectangle((0, 0), 1, 1, color="#cfcfcf"),
         plt.Line2D([], [], ls="", marker="o", color=BLUE, ms=4),
         plt.Line2D([], [], ls="", marker="x", color=ORANGE, ms=4, mew=1.2)]
    fig.legend(h, ["mechanism changed (published graph)", "alarm, correct",
                   "alarm, not changed"], loc="upper left", ncol=3, frameon=False,
               fontsize=7, bbox_to_anchor=(0.16, 0.695))
    fig.savefig(os.path.join(OUT, "fig_wind.png"), dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(1)                 # as the experiments' __main__
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1:] or ["robot", "wind"]
    if "robot" in which:
        robot_figure()
    if "wind" in which:
        wind_figure()
