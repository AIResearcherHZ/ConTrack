#!/usr/bin/env python
"""在 MuJoCo 里纯运动学回放 xArm+xHand 的参考 .h5 轨迹:qpos 驱动关节 + mocap 移动物体。

qpos 列按关节名匹配模型,纯手模型只动手指、忽略臂的列;不指定 --model 时按 is_rhand 自动选左右手。

    python scripts/visualize_h5_mujoco.py --data <clip.h5>                      # 交互窗口
    python scripts/visualize_h5_mujoco.py --data <clip.h5> --model xhand_left   # 换模型
    python scripts/visualize_h5_mujoco.py --data <clip.h5> --check shot.png --frame 30  # 无窗口渲染单帧

交互窗口:空格=暂停/继续,鼠标=旋转/缩放,数字键 0-4 切换 geom 分组。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np

import mujoco

REPO_ROOT = Path(__file__).resolve().parent
ASSETS = REPO_ROOT / "assets"

# 默认数据目录:不指定 --data 时,自动取这里第一个 .h5 clip。
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "xhand"


def default_clip() -> Path | None:
    """返回默认数据目录里第一个 .h5(按文件名排序),没有则返回 None。"""
    if not DEFAULT_DATA_DIR.is_dir():
        return None
    clips = sorted(DEFAULT_DATA_DIR.glob("*.h5"))
    return clips[0] if clips else None


# 模块加载时就解析出默认 clip,作为 --data 的真实默认值。
DEFAULT_CLIP = default_clip()

# 逻辑模型名 -> URDF 路径。新增模型在这里加一项即可。
MODEL_REGISTRY: dict[str, Path] = {
    "xarm_xhand_left": ASSETS / "urdf" / "xarm_xhand_left.urdf",
    "xarm_xhand_right": ASSETS / "urdf" / "xarm_xhand_right.urdf",
    "xarm_xhand_left_simplified": ASSETS
    / "urdf_simplify_collision"
    / "xarm_xhand_left-simplified.urdf",
    "xarm_xhand_right_simplified": ASSETS
    / "urdf_simplify_collision"
    / "xarm_xhand_right-simplified.urdf",
    "xhand_left": ASSETS / "urdf" / "xhand_left.urdf",
    "xhand_right": ASSETS / "urdf" / "xhand_right.urdf",
    "xarm": ASSETS / "urdf" / "xarm.urdf",
}

# qpos 列顺序固定:7 臂关节 + 12 手关节(与 ConTrack.robots.xarm_xhand_{left,right} 一致)。
XARM_JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]
HAND_JOINT_NAMES = {
    side: [
        f"{side}_hand_thumb_bend_joint",
        f"{side}_hand_thumb_rota_joint1",
        f"{side}_hand_thumb_rota_joint2",
        f"{side}_hand_index_bend_joint",
        f"{side}_hand_index_joint1",
        f"{side}_hand_index_joint2",
        f"{side}_hand_mid_joint1",
        f"{side}_hand_mid_joint2",
        f"{side}_hand_ring_joint1",
        f"{side}_hand_ring_joint2",
        f"{side}_hand_pinky_joint1",
        f"{side}_hand_pinky_joint2",
    ]
    for side in ("left", "right")
}


def column_joint_names(side: str) -> list[str]:
    """返回某只手 qpos 各列对应的 19 个关节名。"""
    return XARM_JOINT_NAMES + HAND_JOINT_NAMES[side]


# --------------------------------------------------------------------------- #
# 读取 clip
# --------------------------------------------------------------------------- #
def load_clip(path: Path) -> dict:
    """从参考 .h5 读取关节轨迹、物体 mesh/轨迹和元数据。"""
    with h5py.File(path, "r") as f:
        qpos = np.asarray(f["qpos"], np.float64)  # (T, H, 19)
        if qpos.ndim == 2:  # 兼容 (T, 19) 的单手 clip
            qpos = qpos[:, None, :]
        h = qpos.shape[1]
        is_rhand = np.asarray(f["is_rhand"], np.uint8).astype(bool).reshape(-1)
        fps = float(np.max(np.asarray(f["fps"], np.float64)))
        urdf_name = [
            s.decode("utf-8") if isinstance(s, (bytes, bytearray)) else str(s)
            for s in np.asarray(f["urdf_name"])
        ]
        if "base_translation" in f:
            base_t = np.asarray(f["base_translation"], np.float64).reshape(-1, 3)
        else:
            base_t = np.zeros((h, 3), np.float64)

        objects = []
        if "object_tracks" in f:
            keys = list(f["object_tracks"].keys())
            if keys and all(k.isdigit() for k in keys):
                keys = sorted(keys, key=int)
            for k in keys:
                g = f["object_tracks"][k]
                if "vertices" not in g or "faces" not in g:
                    continue
                objects.append(
                    {
                        "name": f"object_{k}",
                        "verts": np.asarray(g["vertices"], np.float64),
                        "faces": np.asarray(g["faces"], np.int32),
                        "transl": np.asarray(g["translations"], np.float64),  # (T,3)
                        "quat_xyzw": np.asarray(
                            g["orientations_xyzw"], np.float64
                        ),  # (T,4)
                    }
                )
    return {
        "qpos": qpos,
        "is_rhand": is_rhand,
        "base_t": base_t,
        "fps": fps,
        "urdf_name": urdf_name,
        "objects": objects,
    }


def resolve_model_path(side: str, model_arg: str | None, urdf_arg: str | None) -> Path:
    """确定某只手的 URDF,优先级:--urdf > --model(注册表或路径) > 按手别自动选。"""
    if urdf_arg:
        p = Path(urdf_arg)
        if not p.exists():
            raise SystemExit(f"--urdf path does not exist: {p}")
        return p
    if model_arg:
        if model_arg in MODEL_REGISTRY:
            return MODEL_REGISTRY[model_arg]
        p = Path(model_arg)
        if p.exists():
            return p
        raise SystemExit(
            f"unknown --model '{model_arg}'. Registered: {sorted(MODEL_REGISTRY)} "
            f"(or pass an existing URDF path via --model/--urdf)."
        )
    return MODEL_REGISTRY[f"xarm_xhand_{side}"]


# --------------------------------------------------------------------------- #
# 组装场景(MjSpec)
# --------------------------------------------------------------------------- #
def _xyzw_to_wxyz(q: np.ndarray) -> list[float]:
    return [float(q[3]), float(q[0]), float(q[1]), float(q[2])]


def _add_world_decor(spec: mujoco.MjSpec) -> None:
    """给 world 加一个地面和两盏灯。"""
    floor = spec.worldbody.add_geom()
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [2.0, 2.0, 0.05]  # 有限 4x4 m,默认取景更紧凑
    floor.rgba = [0.3, 0.3, 0.35, 1.0]
    for pos in ([0.5, 0.5, 2.0], [-0.5, -0.5, 2.0]):
        light = spec.worldbody.add_light()
        light.pos = pos
        light.dir = [-p for p in pos]
        light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL


def _add_object(spec: mujoco.MjSpec, obj: dict, idx: int) -> str:
    """把 clip 物体作为 user mesh 挂到 mocap body 上,返回 body 名。"""
    mesh = spec.add_mesh()
    mesh.name = f"objmesh_{idx}"
    mesh.uservert = obj["verts"].reshape(-1).astype(np.float64)
    mesh.userface = obj["faces"].reshape(-1).astype(np.int32)

    body = spec.worldbody.add_body()
    body.name = f"obj_{idx}"
    body.mocap = True
    body.pos = [float(x) for x in obj["transl"][0]]
    body.quat = _xyzw_to_wxyz(obj["quat_xyzw"][0])

    geom = body.add_geom()
    geom.type = mujoco.mjtGeom.mjGEOM_MESH
    geom.meshname = f"objmesh_{idx}"
    geom.rgba = [0.85, 0.45, 0.30, 1.0]
    # 别设 contype/conaffinity=0:编译器会把不可碰撞的 mesh geom 连 mesh 一起裁掉(回放纯运动学,碰撞标志无意义)。
    return body.name


def _set_base_pos(spec: mujoco.MjSpec, pos: np.ndarray) -> None:
    """按 base_translation 平移机器人根 body(接近 0 时不动)。"""
    if np.allclose(pos, 0.0):
        return
    bodies = spec.worldbody.bodies
    if bodies:
        bodies[0].pos = [float(x) for x in pos]


def _sanitize_inertials(spec: mujoco.MjSpec) -> None:
    """把退化的显式惯量(占位 fullinertia=[v]*6,秩亏、有零本征值)换成等迹各向同性对角阵。"""
    for body in spec.bodies:
        if not body.explicitinertial:
            continue
        fi = np.asarray(body.fullinertia, dtype=np.float64)
        if not np.all(np.isfinite(fi)):
            continue
        mat = np.array(
            [[fi[0], fi[3], fi[4]], [fi[3], fi[1], fi[5]], [fi[4], fi[5], fi[2]]]
        )
        trace = float(np.trace(mat))
        if trace > 0.0 and np.linalg.eigvalsh(mat).min() <= 1e-12:
            d = max(trace / 3.0, 1e-9)
            body.fullinertia = [d, d, d, 0.0, 0.0, 0.0]


def build_scene(
    clip: dict, model_arg: str | None, urdf_arg: str | None, show_objects: bool
):
    """为 clip 编译 MuJoCo 模型,返回 (model, data, sides, prefixes, paths)。"""
    qpos = clip["qpos"]
    n_hands = qpos.shape[1]
    sides = ["right" if r else "left" for r in clip["is_rhand"]]
    paths = [resolve_model_path(sides[h], model_arg, urdf_arg) for h in range(n_hands)]

    if n_hands == 1:
        spec = mujoco.MjSpec.from_file(str(paths[0]))
        prefixes = [""]
        _set_base_pos(spec, clip["base_t"][0])
    else:
        spec = mujoco.MjSpec()
        prefixes = []
        for h in range(n_hands):
            child = mujoco.MjSpec.from_file(str(paths[h]))
            prefix = f"h{h}_"
            frame = spec.worldbody.add_frame()
            frame.pos = [float(x) for x in clip["base_t"][h]]
            frame.attach_body(child.worldbody, prefix, "")
            prefixes.append(prefix)

    _add_world_decor(spec)
    if show_objects:
        for i in range(len(clip["objects"])):
            _add_object(spec, clip["objects"][i], i)

    # 回放纯运动学,放宽惯量校验:balanceinertia 修主惯量三角不等式,_sanitize_inertials 修退化的非对角惯量。
    spec.compiler.balanceinertia = True
    _sanitize_inertials(spec)

    # 离屏渲染缓冲调大(给 --check 用)+ 默认相机角度。
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.global_.azimuth = 135.0
    spec.visual.global_.elevation = -20.0

    # 把相机对准工作区(基座 + 物体轨迹),默认视角更紧凑。
    pts = [np.asarray(clip["base_t"], np.float64).reshape(-1, 3)]
    for o in clip["objects"]:
        pts.append(np.asarray(o["transl"], np.float64).reshape(-1, 3))
    pts = np.concatenate(pts, axis=0)
    lo, hi = pts.min(0), pts.max(0)
    center = 0.5 * (lo + hi)
    center[2] = max(center[2], 0.25)  # 略微抬高,对准臂/手
    spec.stat.center = center.tolist()
    spec.stat.extent = float(max(0.8, 1.4 * np.linalg.norm(hi - lo)))

    model = spec.compile()
    data = mujoco.MjData(model)
    return model, data, sides, prefixes, paths


# --------------------------------------------------------------------------- #
# 逐帧驱动
# --------------------------------------------------------------------------- #
def build_qpos_index(model, sides, prefixes):
    """逐手列出模型中存在的关节的 (qpos 列, qposadr) 对。"""
    mapping = []
    for side, pfx in zip(sides, prefixes):
        names = column_joint_names(side)
        cols = []
        for col, name in enumerate(names):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, pfx + name)
            if jid >= 0:
                cols.append((col, int(model.jnt_qposadr[jid])))
        mapping.append(cols)
    return mapping


def build_object_index(model, n_objects):
    """返回模型中已添加物体 body 的 [(mocap_id, 序号)]。"""
    out = []
    for i in range(n_objects):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{i}")
        if bid >= 0:
            out.append((int(model.body_mocapid[bid]), i))
    return out


def apply_frame(model, data, t, clip, qpos_index, obj_index):
    """写入第 t 帧的手关节角和物体 mocap 位姿,并跑一次 FK。"""
    qpos = clip["qpos"]
    t_h = min(t, qpos.shape[0] - 1)
    for hand, cols in enumerate(qpos_index):
        for col, adr in cols:
            data.qpos[adr] = qpos[t_h, hand, col]
    for mocap_id, obj_i in obj_index:
        obj = clip["objects"][obj_i]
        t_o = min(t, obj["transl"].shape[0] - 1)
        data.mocap_pos[mocap_id] = obj["transl"][t_o]
        data.mocap_quat[mocap_id] = _xyzw_to_wxyz(obj["quat_xyzw"][t_o])
    mujoco.mj_forward(model, data)


# --------------------------------------------------------------------------- #
# 运行模式
# --------------------------------------------------------------------------- #
def run_check(model, data, clip, qpos_index, obj_index, frame, out_png):
    """无窗口:离屏渲染单帧到 PNG。"""
    import imageio.v2 as imageio

    t = frame if frame >= 0 else clip["qpos"].shape[0] // 2
    apply_frame(model, data, t, clip, qpos_index, obj_index)
    width, height = 1280, 960
    with mujoco.Renderer(model, height, width) as renderer:
        renderer.update_scene(data, camera=-1)
        img = renderer.render()
    imageio.imwrite(out_png, img)
    print(f"[check] rendered frame {t} -> {out_png}  (img {img.shape}, "
          f"mean {img.mean():.1f})")


def run_viewer(model, data, clip, qpos_index, obj_index, fps, speed, loop, static_frame):
    """打开交互窗口,循环播放 clip。"""
    import mujoco.viewer

    n_frames = clip["qpos"].shape[0]
    state = {"paused": False, "t": 0}

    def key_callback(keycode):
        if keycode == 32:  # 空格键
            state["paused"] = not state["paused"]
            print("[viewer] " + ("paused" if state["paused"] else "playing"))

    dt = 1.0 / max(fps * speed, 1e-6)
    with mujoco.viewer.launch_passive(
        model, data, key_callback=key_callback
    ) as viewer:
        if static_frame >= 0:
            apply_frame(model, data, static_frame, clip, qpos_index, obj_index)
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
            return
        while viewer.is_running():
            tic = time.perf_counter()
            apply_frame(model, data, state["t"], clip, qpos_index, obj_index)
            viewer.sync()
            if not state["paused"]:
                state["t"] += 1
                if state["t"] >= n_frames:
                    state["t"] = 0 if loop else n_frames - 1
            time.sleep(max(0.0, dt - (time.perf_counter() - tic)))


# --------------------------------------------------------------------------- #
# 命令行
# --------------------------------------------------------------------------- #
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="在 MuJoCo 里可视化 xArm+xHand 的 .h5 参考 clip。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data",
        default=str(DEFAULT_CLIP) if DEFAULT_CLIP is not None else "",
        help="参考 .h5 clip 的路径。默认取 data/xhand/ 下第一个 .h5。",
    )
    parser.add_argument(
        "--model",
        default="",
        help=f"模型名 {sorted(MODEL_REGISTRY)} 或 URDF 路径。默认按 clip 的 is_rhand 自动选。",
    )
    parser.add_argument("--urdf", default="", help="任意 URDF 路径(覆盖 --model)。")
    parser.add_argument("--fps", type=float, default=0.0, help="覆盖回放帧率。")
    parser.add_argument("--speed", type=float, default=1.0, help="回放速度系数。")
    parser.add_argument(
        "--no-loop", dest="loop", action="store_false", default=True, help="只播放一次,不循环。"
    )
    parser.add_argument(
        "--no-objects", dest="objects", action="store_false", default=True, help="隐藏被操作物体。"
    )
    parser.add_argument(
        "--frame", type=int, default=-1, help="只显示某一帧(静态)。"
    )
    parser.add_argument(
        "--check",
        nargs="?",
        const="h5_mujoco_check.png",
        default="",
        metavar="OUT.png",
        help="无窗口模式:渲染单帧到 PNG 后退出。",
    )
    args = parser.parse_args(argv)

    if not args.data:
        raise SystemExit(
            f"--data 为空,且默认目录里没有 .h5:{DEFAULT_DATA_DIR}"
        )
    data_path = Path(args.data)
    if not data_path.exists():
        alt = REPO_ROOT / args.data
        if alt.exists():
            data_path = alt
        else:
            raise SystemExit(f"--data not found: {args.data}")

    clip = load_clip(data_path)
    model, data, sides, prefixes, paths = build_scene(
        clip, args.model, args.urdf, args.objects
    )
    qpos_index = build_qpos_index(model, sides, prefixes)
    obj_index = build_object_index(model, len(clip["objects"])) if args.objects else []
    fps = args.fps if args.fps > 0 else clip["fps"]

    n_frames, n_hands = clip["qpos"].shape[0], clip["qpos"].shape[1]
    print(f"clip      : {data_path.name}")
    print(f"frames    : {n_frames}  @ {clip['fps']:.3g} fps  (play {fps:.3g} fps x{args.speed})")
    print(f"hands     : {n_hands}  is_rhand={clip['is_rhand'].astype(int).tolist()}  "
          f"urdf_name={clip['urdf_name']}")
    for h in range(n_hands):
        mapped = len(qpos_index[h])
        print(f"  hand[{h}] side={sides[h]:5s} model={paths[h].name}  "
              f"mapped {mapped}/19 qpos columns")
    print(f"objects   : {len(obj_index)} shown / {len(clip['objects'])} in clip")
    print(f"mujoco    : {mujoco.__version__}  (nq={model.nq}, ngeom={model.ngeom}, "
          f"nmocap={model.nmocap})")

    if args.check:
        run_check(model, data, clip, qpos_index, obj_index, args.frame, args.check)
        return

    print("controls  : Space=pause/resume, mouse=orbit/zoom, keys 0-4 toggle geom groups")
    run_viewer(
        model, data, clip, qpos_index, obj_index, fps, args.speed, args.loop, args.frame
    )


if __name__ == "__main__":
    main()
