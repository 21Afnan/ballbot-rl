"""Side-by-side GIF: the paper's robot and ours, same ground, one 10 N push after 2 s."""
import io

from PIL import Image

from ..app.server import CHUNK, FIRST_GROUND, Robot
from ..evaluate import PUSH_AT
from ..paths import FIGURES

robots, frames = [Robot("authors"), Robot("fast_s0")], []
for r in robots:
    r.reset(FIRST_GROUND)
for step in range(0, 3000, CHUNK):
    if step == PUSH_AT:
        for r in robots:
            r.env.start_push(10, 0.0)
    for r in robots:
        if r.state == "driving":
            r.advance()
    if step % (2 * CHUNK) == 0:
        both = Image.new("RGB", (960, 240))
        for i, r in enumerate(robots):
            both.paste(Image.open(io.BytesIO(r.jpeg)).crop((130, 30, 670, 300)).resize((480, 240)), (480 * i, 0))
        frames.append(both)
frames[0].save(FIGURES / "both.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)
print([r.report() for r in robots], len(frames))
