"""Annotated video recording for highway-env episodes (captions + vehicle labels)."""
import os

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
CJK_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
VEHICLE_COLORS = [(230, 60, 60), (255, 150, 0)]
FRAME_EVERY = 5  # keep every 5th 100 Hz frame -> 20 frames per simulated second
VIDEO_FPS = 10   # played at half speed so the captions are readable


def font(size, text=""):
    path = CJK_FONT_PATH if any(ord(ch) > 0x2E80 for ch in text) and os.path.exists(CJK_FONT_PATH) else FONT_PATH
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


class AnnotatedRecorder:
    """Stands in for gymnasium's RecordVideo so highway-env streams intermediate frames to us."""

    def __init__(self, env, path, header_lines=4):
        self.env = env
        self.lines = []
        self.counter = 0
        width = env.config["screen_width"]
        self.font_size = 15 if width >= 1000 else 13
        self.banner_h = (self.font_size + 6) * header_lines + 8
        self.banner_h += self.banner_h % 2
        self.writer = imageio.get_writer(path, fps=VIDEO_FPS, codec="libx264", quality=7,
                                         macro_block_size=1, pixelformat="yuv420p")
        self.last_frame = None
        env.render()  # create the viewer so intermediate frames are forwarded
        env.set_record_video_wrapper(self)

    @property
    def video_recorder(self):
        return self

    def capture_frame(self, force=False):
        self.counter += 1
        if not force and self.counter % FRAME_EVERY:
            return
        frame = self.env.render()
        if frame is None:
            return
        self.last_frame = self._annotate(frame)
        self.writer.append_data(self.last_frame)

    def _annotate(self, frame):
        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img)
        surface = self.env.viewer.sim_surface
        for i, v in enumerate(self.env.controlled_vehicles):
            px, py = surface.pos2pix(v.position[0], v.position[1])
            color = VEHICLE_COLORS[i % len(VEHICLE_COLORS)]
            draw.rectangle([px - 9, py - 26, px + 9, py - 8], fill=color)
            draw.text((px - 5, py - 26), str(i), fill=(255, 255, 255), font=font(14))
        out = Image.new("RGB", (img.width, img.height + self.banner_h), (20, 20, 28))
        out.paste(img, (0, self.banner_h))
        draw = ImageDraw.Draw(out)
        y = 4
        for text, color in self.lines:
            draw.text((8, y), text, fill=color, font=font(self.font_size, text))
            y += self.font_size + 6
        return np.asarray(out)

    def hold(self, seconds):
        if self.last_frame is not None:
            for _ in range(int(seconds * VIDEO_FPS)):
                self.writer.append_data(self.last_frame)

    def close(self):
        self.writer.close()
