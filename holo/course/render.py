"""Three-panel rendering (fixed side view, chase view, top-down trace) for course rollouts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw

from holo.course.contract import CommandMode
from holo.course.layouts import ChallengeLayout, course_boundary_boxes


OBSTACLE_COLORS: dict[str, tuple[int, int, int]] = {
    "boundary": (31, 111, 172),
    "low_bar": (242, 157, 25),
    "tall_bar": (214, 46, 36),
    "tall_block": (214, 46, 36),
    "aperture_gate": (140, 64, 184),
}

TERRAIN_COLORS: dict[str, tuple[int, int, int]] = {
    "flat": (199, 220, 199),
    "sand": (225, 195, 119),
    "rocks": (174, 181, 191),
    "hills": (170, 211, 170),
    "steps": (184, 195, 211),
}


@dataclass(frozen=True)
class CourseCameraSpec:
    lookat: tuple[float, float, float]
    distance: float


def course_camera_spec(layout: ChallengeLayout) -> CourseCameraSpec:
    """Frame the complete course instead of using a C1-sized hard-coded view."""
    boxes = (*layout.obstacles, *course_boundary_boxes(layout))
    xs = [layout.start_xy[0], *(waypoint.x_m for waypoint in layout.waypoints)]
    ys = [layout.start_xy[1], *(waypoint.y_m for waypoint in layout.waypoints)]
    for box in boxes:
        lower_x, upper_x, lower_y, upper_y = box.bounds
        xs.extend((lower_x, upper_x))
        ys.extend((lower_y, upper_y))
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    return CourseCameraSpec(
        lookat=((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0, 0.28),
        distance=max(4.6, 1.12 * span_x, 2.2 * span_y),
    )


@dataclass(frozen=True)
class RenderOverlay:
    command_mode: CommandMode
    command_vx: float
    command_vy: float
    command_yaw_rate: float
    measured_vx: float
    measured_vy: float
    measured_yaw_rate: float
    contact_count: float | None = None

    def lines(self) -> tuple[str, str]:
        return (
            (
                f"MODE: {self.command_mode.value}"
                + (
                    f" | SUPPORT: {self.contact_count:.0f} feet"
                    if self.contact_count is not None
                    else ""
                )
            ),
            (
                f"cmd [vx {self.command_vx:+.2f}, vy {self.command_vy:+.2f}, "
                f"yaw {self.command_yaw_rate:+.2f}]  "
                f"meas [{self.measured_vx:+.2f}, {self.measured_vy:+.2f}, "
                f"{self.measured_yaw_rate:+.2f}]"
            ),
        )


def _image(value: Image.Image | np.ndarray) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    array = np.asarray(value)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array).convert("RGB")


def _fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    copy = image.copy()
    copy.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    canvas.paste(copy, ((size[0] - copy.width) // 2, (size[1] - copy.height) // 2))
    return canvas


def top_down_panel(
    layout: ChallengeLayout,
    realised_path_xy: Sequence[Sequence[float]],
    *,
    size: tuple[int, int] = (480, 360),
    robot_xy: tuple[float, float] | None = None,
    commanded_heading_rad: float | None = None,
    measured_heading_rad: float | None = None,
) -> Image.Image:
    """Draw terrain, walls, typed obstacles, path, and live heading arrows."""
    path = np.asarray(realised_path_xy, dtype=float)
    boxes = (*layout.obstacles, *course_boundary_boxes(layout))
    coordinates = [layout.start_xy]
    coordinates.extend((waypoint.x_m, waypoint.y_m) for waypoint in layout.waypoints)
    for obstacle in boxes:
        lower_x, upper_x, lower_y, upper_y = obstacle.bounds
        coordinates.extend(((lower_x, lower_y), (upper_x, upper_y)))
    if path.size:
        coordinates.extend(map(tuple, path))
    if robot_xy is not None:
        coordinates.append(robot_xy)
    xs, ys = zip(*coordinates)
    margin = 0.5
    minimum_x, maximum_x = min(xs) - margin, max(xs) + margin
    minimum_y, maximum_y = min(ys) - margin, max(ys) + margin
    padding = 22
    scale = min(
        (size[0] - 2 * padding) / max(maximum_x - minimum_x, 1e-6),
        (size[1] - 2 * padding) / max(maximum_y - minimum_y, 1e-6),
    )

    def pixel(point: tuple[float, float]) -> tuple[int, int]:
        return (
            int(padding + (point[0] - minimum_x) * scale),
            int(size[1] - padding - (point[1] - minimum_y) * scale),
        )

    image = Image.new("RGB", size, TERRAIN_COLORS[layout.terrain_profile])
    draw = ImageDraw.Draw(image)
    for obstacle in boxes:
        lower_x, upper_x, lower_y, upper_y = obstacle.bounds
        left, bottom = pixel((lower_x, lower_y))
        right, top = pixel((upper_x, upper_y))
        fill = OBSTACLE_COLORS.get(obstacle.kind, OBSTACLE_COLORS["tall_block"])
        draw.rectangle((left, top, right, bottom), fill=fill, outline=(35, 35, 40), width=2)
    for index, waypoint in enumerate(layout.waypoints, start=1):
        x, y = pixel((waypoint.x_m, waypoint.y_m))
        radius = max(4, int(waypoint.capture_radius_m * scale))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=(33, 95, 154), width=3)
        draw.text((x + radius + 2, y - radius), str(index), fill=(20, 55, 90))
    if path.ndim == 2 and path.shape[0] >= 2:
        draw.line([pixel(tuple(point)) for point in path], fill=(26, 145, 111), width=4)
    robot = robot_xy or (tuple(path[-1]) if path.ndim == 2 and path.shape[0] else layout.start_xy)

    def heading_arrow(angle: float, color: tuple[int, int, int], width: int) -> None:
        origin = pixel(robot)
        tip_world = (robot[0] + 0.55 * np.cos(angle), robot[1] + 0.55 * np.sin(angle))
        tip = pixel(tip_world)
        draw.line((origin, tip), fill=color, width=width)
        draw.ellipse((origin[0] - 5, origin[1] - 5, origin[0] + 5, origin[1] + 5), fill=(20, 25, 32))

    heading_arrow(
        layout.start_heading_rad if commanded_heading_rad is None else commanded_heading_rad,
        (255, 214, 45),
        6,
    )
    if measured_heading_rad is not None:
        heading_arrow(measured_heading_rad, (17, 78, 122), 3)
    draw.rectangle((5, 30, size[0] - 5, 68), fill=(248, 250, 252), outline=(40, 45, 55))
    draw.text((11, 34), f"TERRAIN: {layout.terrain_profile.upper()} | yellow=commanded, blue=measured", fill=(15, 25, 35))
    draw.text((11, 50), "orange=low bar  red=tall block  purple=aperture  blue=wall", fill=(15, 25, 35))
    return image


def compose_three_panel_frame(
    world_side: Image.Image | np.ndarray,
    chase: Image.Image | np.ndarray,
    top_down: Image.Image | np.ndarray,
    overlay: RenderOverlay,
    *,
    panel_size: tuple[int, int] = (480, 360),
) -> Image.Image:
    panels = [_fit(_image(value), panel_size) for value in (world_side, chase, top_down)]
    caption_height = 74
    canvas = Image.new("RGB", (panel_size[0] * 3, panel_size[1] + caption_height), "white")
    labels = ("FIXED WORLD SIDE", "CHASE", "TOP-DOWN TRACE")
    draw = ImageDraw.Draw(canvas)
    for index, panel in enumerate(panels):
        x = index * panel_size[0]
        canvas.paste(panel, (x, caption_height))
        draw.text((x + 8, caption_height + 8), labels[index], fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    first, second = overlay.lines()
    draw.rectangle((0, 0, canvas.width, caption_height), fill=(20, 27, 38))
    draw.text((14, 10), first, fill=(255, 205, 80))
    draw.text((14, 38), second, fill=(245, 247, 250))
    return canvas


def write_three_panel_gif(
    frames: Iterable[Image.Image],
    output: str | Path,
    *,
    fps: int,
) -> Path:
    values = [frame.convert("RGB") for frame in frames]
    if not values or fps <= 0:
        raise ValueError("GIF output requires frames and a positive frame rate")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    values[0].save(
        path,
        save_all=True,
        append_images=values[1:],
        duration=round(1000 / fps),
        loop=0,
        disposal=2,
    )
    return path


__all__ = [
    "RenderOverlay",
    "CourseCameraSpec",
    "course_camera_spec",
    "compose_three_panel_frame",
    "top_down_panel",
    "write_three_panel_gif",
]
