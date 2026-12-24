"""Side-by-side test app: the paper's robot and ours on the same ground, in the browser.

    python -m ballbot.app

One thread owns both simulations and all drawing; web requests only leave commands in a queue.
"""
import io
import json
import os
import queue
import subprocess
import sys
import threading
import time
import types
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ["SHIM_MCCOMPAT"] = "0x800000001"  # laptops with two graphics chips: use the NVIDIA one, 3 times faster
import mujoco
import numpy as np
import torch
from PIL import Image

from .. import ballbot_env
from ..ballbot_env import Ballbot
from ..demo import follow
from ..evaluate import PUSH_AT, load_agent
from ..paths import RESULTS, ROOT
from . import look

HERE = Path(__file__).resolve().parent
PORT = 8017  # 8000 is a common port, other programs use it
FONTS = ("fonts/jakarta.woff2", "fonts/inter.woff2", "fonts/geistmono.woff2")
CHUNK = 20  # simulation steps per picture (0.04 s)
FIRST_GROUND = 4001
OURS = [f"{r}_s{s}" for r in ("fast", "steady", "own") for s in range(6)] + ["robust_s1"]


class Robot:
    def __init__(self, agent):
        self.model, sensors = load_agent(agent)
        self.env = Ballbot(max_steps=10**9, **sensors)
        self.env._reset_goal_and_reward_objs = lambda: self.env.set_goal(np.pi / 2)  # both start the same way
        self.env.model.vis.global_.offwidth, self.env.model.vis.global_.offheight = 800, 400
        self.color = look.PAPER if agent == "authors" else look.OURS
        look.dress(self.env.model, self.color)
        self.env.model.vis.quality.shadowsize, self.env.model.vis.quality.offsamples = 1024, 4  # the defaults draw slower
        self.renderer = mujoco.Renderer(self.env.model, 400, 800)
        self.camera, self.eyes = mujoco.MjvCamera(), "real"

    def use(self, agent):
        self.model, sensors = load_agent(agent)
        self.env.own_frame = sensors.get("own_frame", False)
        self.color = look.OURS if self.env.own_frame else look.OLD
        look.paint(self.env.model, self.color)

    def reset(self, ground):
        self.env.terrains = [ground]
        self.obs, info = self.env.reset(seed=ground)
        ballbot_env._new_terrain_only(types.SimpleNamespace(_renderer_rgb=self.renderer, _renderer_d=None), self.env.model)
        self.state, self.frozen, self.turned, self.score, self.driven = "driving", None, 0.0, 0.0, 0.0
        self.dots, self.trail = look.ground_dots(self.env.model), []
        self.heading = self._heading()
        self.path = [info["pos2d"]]
        self.draw()

    def _heading(self):
        return ballbot_env.remove_heading(self.env.data.xquat[self.env.base])[1]

    def advance(self):
        for _ in range(CHUNK):
            if self.eyes != "real":
                images = {k: self.obs[k] for k in ("rgbd_0", "rgbd_1")}
                self.frozen = self.frozen or images
                self.obs.update(self.frozen if self.eyes == "frozen" else {k: np.zeros_like(v) for k, v in images.items()})
            self.obs, reward, done, _, info = self.env.step(self.model.predict(self.obs, deterministic=True)[0])
            self.score += reward
            if done:
                self.state = "fell"
                break
        new = self._heading()
        self.turned += (new - self.heading + np.pi) % (2 * np.pi) - np.pi
        self.heading = new
        self.driven += float(np.linalg.norm(info["pos2d"] - self.path[-1]))
        self.path = (self.path + [info["pos2d"]])[-13:]  # the last half second
        if self.env.step_counter > 100:
            self.trail.append(look.ground_below(self.env))
        if self.state == "driving" and abs(info["pos2d"]).max() > 4.5:
            self.state = "edge"
        self.draw()

    def draw(self):
        follow(self.camera, self.env)
        self.camera.elevation = -28
        picture = look.picture(self.renderer, self.env, self.camera, self.dots, self.trail[-300:], self.color)
        out = io.BytesIO()
        Image.fromarray(picture).save(out, "JPEG", quality=88)
        self.jpeg = out.getvalue()

    def report(self):
        speed = (self.path[-1] - self.path[0]) @ self.env.goal_2d / max(1, len(self.path) - 1) / (CHUNK * 0.002)
        return dict(state=self.state, time=round(self.env.step_counter * 0.002, 2), speed=round(float(speed), 2),
                    turned=round(float(np.degrees(self.turned))), score=round(self.score, 1), tilt=round(look.tilt(self.env), 1),
                    driven=round(self.driven, 2), pushed=bool(self.env.force.any()))


class Arena:
    """Runs both robots in step with each other."""

    def __init__(self):
        self.commands, self.ready, self.seen = queue.Queue(), False, time.time()
        self.ground, self.agent, self.plan, self.playing, self.run_number = FIRST_GROUND, "fast_s0", {}, False, 0

    def handle(self, c):
        what = c.get("do")
        if what == "start":
            self.ground = int(c.get("ground", self.ground))
            if c.get("agent", self.agent) in OURS and c.get("agent", self.agent) != self.agent:
                self.agent = c["agent"]
                self.robots[1].use(self.agent)
            if c.get("eyes") in ("real", "frozen", "zero"):
                self.robots[0].eyes = c["eyes"]
            self.plan = c.get("plan", {})  # {"push": newtons} or {"steer": degrees}, 2 s after the start
            self.clock, self.playing = 0, True
            for r in self.robots:
                r.reset(self.ground)
            self.run_number += 1  # last, so the page never counts an old fall for the new run
        elif what == "push":
            angle = np.random.uniform(0, 2 * np.pi)
            for r in self.robots:  # the same push, from the same side
                r.env.start_push(min(100.0, float(c["newtons"])), angle)
        elif what == "steer":
            self.robots[1].env.set_goal(np.radians(float(c["degrees"])))
        elif what == "pause":
            self.playing = not self.playing

    def run(self):
        self.robots = [Robot("authors"), Robot(self.agent)]
        self.handle(dict(do="start"))
        self.playing, self.ready = False, True
        while True:
            start = time.perf_counter()
            while not self.commands.empty():
                self.handle(self.commands.get())
            moving = [r for r in self.robots if r.state == "driving"]
            if self.playing and moving and time.time() - self.seen < 3:  # rest when no page is open
                if self.clock == PUSH_AT and self.plan:
                    self.handle({"do": "push", "newtons": self.plan["push"]} if "push" in self.plan
                                else {"do": "steer", "degrees": self.plan["steer"]})
                for r in moving:
                    r.advance()
                self.clock += CHUNK
            time.sleep(max(0.001, CHUNK * 0.002 - (time.perf_counter() - start)))

    def report(self):
        self.seen = time.time()
        if not self.ready:
            return dict(ready=False)
        return dict(ready=True, run=self.run_number, playing=self.playing, ground=self.ground, agent=self.agent,
                    eyes=self.robots[0].eyes, robots=[r.report() for r in self.robots])


class Checks:
    """Runs the test cases in a separate process and keeps what it prints."""
    lines, process = [], None

    def start(self):
        if self.process is None or self.process.poll() is not None:
            self.lines = []
            self.process = subprocess.Popen([sys.executable, "-m", "pytest", "-v", "--tb=line", "-p", "no:cacheprovider", "tests"],
                                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            threading.Thread(target=lambda p, out: [out.append(x.rstrip()) for x in p.stdout],
                             args=(self.process, self.lines), daemon=True).start()

    def report(self):
        return dict(running=self.process is not None and self.process.poll() is None, lines=list(self.lines))


arena, checks = Arena(), Checks()


class Web(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send(self, body, kind="application/json", code=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0].strip("/")
        if path == "":
            self.send((HERE / "app.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "state":
            self.send(arena.report())
        elif path in ("frame/0", "frame/1") and arena.ready:
            self.send(arena.robots[int(path[-1])].jpeg, "image/jpeg")
        elif path == "checks":
            self.send(checks.report())
        elif path == "data":
            self.send((RESULTS / "data.json").read_bytes())
        elif path in FONTS:
            self.send((HERE / path).read_bytes(), "font/woff2")
        else:
            self.send(b"not found", "text/plain", 404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path == "/checks":
            checks.start()
        else:
            arena.commands.put(json.loads(body))
        self.send({})

    def log_message(self, *args):
        pass


def main():
    torch.set_num_threads(1)  # faster for networks this small
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Web)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Open http://localhost:{PORT}  (close this window to stop)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(f"http://localhost:{PORT}")
    arena.run()
