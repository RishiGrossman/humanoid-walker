"""Render real MuJoCo geometry in software, without native OpenGL windows."""
import numpy as np
import mujoco
from PIL import Image, ImageDraw


def frame(physics, caption=""):
    model, data = physics.model, physics.data
    canvas = Image.new("RGB", (960, 720), "#101a2b")
    draw = ImageDraw.Draw(canvas)
    center = data.xpos[1].copy()

    def project(point):
        x, y, z = point
        dx, dy = x - center[0], y - center[1]
        return (480 + 190 * (0.86 * dx + 0.5 * dy),
                590 + 45 * (-0.5 * dx + 0.86 * dy) - 190 * z)

    for offset in range(-6, 7):
        x = np.floor(center[0]) + offset
        y = np.floor(center[1]) + offset
        draw.line([project((x, center[1]-6, 0)), project((x, center[1]+6, 0))], fill="#25354b", width=1)
        draw.line([project((center[0]-6, y, 0)), project((center[0]+6, y, 0))], fill="#25354b", width=1)
    indices = sorted(range(1, model.ngeom), key=lambda i: -0.5 * data.geom_xpos[i, 0] + 0.86 * data.geom_xpos[i, 1])
    for i in indices:
        pos, size = data.geom_xpos[i], model.geom_size[i]
        kind = int(model.geom_type[i])
        color = tuple(int(v * 255) for v in model.geom_rgba[i, :3])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ''
        if name.startswith('left_') and any(part in name for part in ('uarm', 'larm', 'hand')):
            color = (99, 209, 255)
        elif name.startswith('right_') and any(part in name for part in ('uarm', 'larm', 'hand')):
            color = (255, 142, 103)
        radius = max(3, int(size[0] * 190))
        if kind in (3, 5):  # capsule / cylinder: local z axis is the long axis
            axis = data.geom_xmat[i].reshape(3, 3)[:, 2] * size[1]
            a, b = project(pos - axis), project(pos + axis)
            draw.line([a, b], fill=color, width=2 * radius)
            for x, y in (a, b):
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
        else:
            x, y = project(pos)
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
    draw.text((32, 28), "HUMANOID / MUJOCO", fill="#72ead1", font_size=23)
    draw.text((32, 65), caption, fill="#e2e8f0", font_size=18)
    draw.text((32, 102), "LEFT ARM: BLUE     RIGHT ARM: ORANGE", fill="#d2deef", font_size=16)
    for name, label, color in [('left_hand', 'L', '#63d1ff'), ('right_hand', 'R', '#ff8e67')]:
        geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom >= 0:
            x, y = project(data.geom_xpos[geom])
            draw.text((x + 16, y - 12), label, fill=color, font_size=22, stroke_width=1, stroke_fill='#101a2b')
    draw.text((32, 674), "Actual simulated body geometry · software preview", fill="#8291a8", font_size=15)
    return np.asarray(canvas)
