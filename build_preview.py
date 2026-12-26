"""Render GitHub media from verified game traces. No browser screenshots needed."""
import argparse
from functools import cache
from math import cos, sin, pi

from PIL import Image, ImageDraw, ImageFont, ImageColor

from build_replay import ROOT, trace

INK = "#09121e"
FIELD = "#0c1926"
LINE = "#233347"
TEXT = "#edf5fa"
DIM = "#9fb3c7"
MINT = "#78f5c1"
ICE = "#83baff"
RED = "#ff7b68"
OUT = ROOT / "viewer"
SEED = 1650387
S = 2


def mix(a, b, f):
    return tuple(round(x+(y-x)*f) for x, y in zip(ImageColor.getrgb(a), ImageColor.getrgb(b)))


@cache
def font(face, size):
    for path in {"text": ("segoeui.ttf", "DejaVuSans.ttf"),
                 "heavy": ("segoeuib.ttf", "DejaVuSans-Bold.ttf"),
                 "mono": ("consola.ttf", "DejaVuSansMono.ttf")}[face]:
        try:
            return ImageFont.truetype(path, size*S)
        except OSError:
            pass
    return ImageFont.load_default(size=size*S)


class Plot:
    def __init__(self, w, h):
        self.size = (w, h)
        self.img = Image.new("RGB", (w*S, h*S), INK)
        self.d = ImageDraw.Draw(self.img)

    def line(self, points, fill, width=1):
        self.d.line([(round(x*S), round(y*S)) for x, y in points],
                    fill=fill, width=round(width*S), joint="curve")

    def dot(self, x, y, r, fill):
        self.d.ellipse(tuple(round(v*S) for v in (x-r, y-r, x+r, y+r)), fill)

    def box(self, bounds, radius, fill, edge=None):
        self.d.rounded_rectangle(tuple(v*S for v in bounds), radius*S, fill, edge, S)

    def label(self, x, y, text, size=20, color=TEXT, face="text", anchor="lm"):
        self.d.text((x*S, y*S), text, font=font(face, size), fill=color, anchor=anchor)

    def apple(self, x, y, r):
        self.dot(x-r*.27, y, r*.77, RED)
        self.dot(x+r*.27, y, r*.77, RED)
        self.line([(x, y-r*.64), (x+r*.43, y-r*1.2)], MINT, r*.19)
        self.dot(x+r*.45, y-r*1.18, r*.21, MINT)
        self.dot(x-r*.5, y-r*.26, r*.13, "#ffd1bd")

    def board(self, game, t, x, y, pitch, cols, color, hero=False):
        f = game["frames"][t]
        w, h = cols*pitch, 15*pitch
        def xy(p):
            return x+(p%cols+.5)*pitch, y+(p//cols+.5)*pitch
        self.box((x-6, y-6, x+w+6, y+h+6), 15, FIELD, LINE)
        for j in range(1, cols):
            for k in range(1, 15):
                self.dot(x+j*pitch, y+k*pitch, 1.15, "#304154")
        if game.get("tracking"):
            for j in range(max(0, t-95), t+1):
                seen = game["frames"][j]["seen"]
                if seen is None:
                    continue
                u, v = seen
                px, py = x+pitch*(.5+u/100), y+pitch*(.5+v/100)
                self.dot(px, py, 3.7, mix(LINE, ICE, 1-(t-j)/100))
            if f["seen"] is None:
                px, py = xy(game["path"][f["end"]-1])
                self.box((px-9, py-9, px+9, py+9), 2, None, ICE)
            else:
                for i in range(4):
                    arc = [(px+13*cos(a*pi/180), py+13*sin(a*pi/180))
                           for a in range(i*90+10, i*90+81, 5)]
                    self.line(arc, ICE, 2)
                self.dot(px, py, 6, TEXT)
        else:
            cells = game["path"][f["end"]-f["len"]:f["end"]]
            points = list(map(xy, cells))
            width = pitch*.62
            for j, (a, b) in enumerate(zip(points, points[1:])):
                strength = j/(len(points)-2)
                tint = mix("#436dc5" if hero else "#35567b", color, strength**.68)
                self.line([a, b], tint, width)
                self.dot(*a, (round(width*S)-1)/(2*S), tint)
                self.dot(*b, (round(width*S)-1)/(2*S), tint)
            hx, hy = points[-1]
            dx, dy = (hx-points[-2][0])/pitch, (hy-points[-2][1])/pitch
            self.dot(hx, hy, pitch*.45, color)
            for side in (-.19, .19):
                self.dot(hx+pitch*(.1*dx-side*dy), hy+pitch*(.1*dy+side*dx), pitch*.088, INK)
        if f["food"] >= 0:
            self.apple(*xy(f["food"]), pitch*.37)

    def finish(self):
        return self.img.resize(self.size, Image.Resampling.LANCZOS)


def cover(game):
    p = Plot(1440, 660)
    for i in range(11):
        p.line([(668+i*9, 0), (462+i*9, 660)], "#0e1c2c")
    # The mark is a three-layer network.
    groups = [[(62, 75), (62, 99)], [(85, 65), (85, 87), (85, 109)], [(108, 87)]]
    for g, h in zip(groups, groups[1:]):
        for a in g:
            for b in h:
                p.line([a, b], "#498d89", 2)
    for group in groups:
        for x, y in group:
            p.dot(x, y, 5, MINT)
    p.label(135, 88, "REINFORCEMENT LEARNING", 24, MINT, "mono")
    p.label(52, 210, "Neural", 120, TEXT, "heavy")
    p.label(52, 337, "Snake", 120, MINT, "heavy")
    p.label(61, 444, "From Gymnasium to Google Snake", 33)
    p.line([(62, 507), (668, 507)], LINE, 2)
    for x, value, label in ((62, "90.95%", "15×15 win rate"), (288, "6,000", "Test games"), (485, "5,823", "Moves per win")):
        p.label(x, 555, value, 41, TEXT, "heavy")
        p.label(x, 605, label, 22, DIM)
    p.board(game, game["summary"]["steps"], 800, 58, 34, 17, MINT, True)
    p.label(796, 612, "BROWSER REPLAY   /   17 × 15", 22, DIM, "mono")
    p.apple(1231, 611, 11)
    p.label(1382, 612, f"{game['frames'][-1]['len']-3} apples", 24, TEXT, "heavy", "rm")
    return p.finish()


def beginning(replay):
    if replay.get("long"):
        return replay["meals"][-6]
    return replay["meals"][90] if "meals" in replay else replay["split"]


def frame(replay, t):
    recorded = "meals" in replay
    p = Plot(1080, 656)
    title = "Google Snake" if recorded else "Same seed, different decisions"
    label = "RECORDED RUN   /   17 × 15" if recorded else "SIMULATOR   /   15 × 15"
    p.label(35, 42, title, 32, TEXT, "heavy")
    p.label(1044, 43, label, 19, DIM, "mono", "rm")
    p.line([(35, 79), (1045, 79)], LINE)
    names = ("Eye tracking", "Inferred body") if recorded else ("Previous policy", "Current policy")
    for i, (game, name, color) in enumerate(zip(replay["games"], names, (ICE, MINT))):
        x, y = 44+525*i, 145
        n, pitch = (17, 27) if recorded else (15, 29)
        t1 = min(t, game["summary"]["steps"])
        f = game["frames"][t1]
        score = f"{f['len']-3} / 222"
        if recorded:
            score = f"{f['len']-3} apples" if i else f"{f['ms']/1000:.1f} s"
        p.label(x, 110, name, 24, color, "heavy")
        p.label(x+465, 110, score, 22, TEXT, "mono", "rm")
        p.board(game, t1, x+(465-n*pitch)//2, y, pitch, n, color)
        if recorded:
            caption = ("Last 96 observations" if f["seen"] else "Blue patch confirmed") if not i else (
                f"Move {t1:,} of {replay['last']:,}")
            p.label(x, 592, caption, 21, DIM)
        else:
            done = t1 == game["summary"]["steps"]
            caption = game["summary"]["outcome"].upper() if done else "MOVE"
            p.label(x+11, 610, f"{caption}   {t1:,}", 20, color if done else DIM, "mono")
    start = beginning(replay)
    p.line([(35, 638), (1045, 638)], LINE, 4)
    p.line([(35, 638), (35+1010*(t-start)/(replay["last"]-start), 638)], MINT, 4)
    return p.finish()


def animate(replay, path):
    live = "meals" in replay
    start = beginning(replay)
    stride = max(1, round((replay["last"]-start)/120)) if replay.get("long") else (3 if live else 4)
    steps = list(range(start, replay["last"], stride))+[replay["last"]]
    if not live:
        steps.insert(1, start+1)
    # A fixed palette stabilizes the type and prevents full-frame GIF updates.
    first = frame(replay, start)
    pal = first.quantize(colors=160, dither=Image.Dither.NONE)
    frames = [frame(replay, t).quantize(palette=pal, dither=Image.Dither.NONE) for t in steps]
    times = [70]*len(steps)
    times[0], times[-1] = 650, 2200
    if not live:
        times[1] = 950
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=times,
                   loop=0, optimize=True)


def survival():
    from survival_study import read
    data = read("confirmation")
    p = Plot(1260, 628)
    p.label(44, 55, "How many games reach each score?", 38, TEXT, "heavy")
    p.label(45, 109, "17 × 15 SIMULATOR    /    600 MATCHED SEEDS    /    FROZEN WEIGHTS", 21, DIM, "mono")
    x = lambda score: 112 + 820*score/248
    y = lambda games: 174 + 344*(1-games/600)
    for games in (600, 450, 300, 150, 0):
        p.line([(x(0), y(games)), (x(248), y(games))], LINE)
        p.label(89, y(games), f"{games}", 21, DIM, "mono", "rm")
    for score in (0, 50, 100, 150, 200, 248):
        p.label(x(score), 549, str(score), 21, DIM, "mono", "mm")
    p.label(x(124), 593, "Apples collected", 23, DIM, "text", "mm")
    for k, color, label in ((0, ICE, "Original inputs"), (241, MINT, "Adjusted inputs")):
        scores = [r["score"] for r in data[k]]
        pts = [(x(i), y(sum(s >= i for s in scores))) for i in range(249)]
        p.line(pts, color, 5)
        xx, yy = pts[-1]
        p.dot(xx, yy, 7, color)
        p.label(969, yy-6, f"{sum(s >= 248 for s in scores)} / 600", 31, color, "heavy")
        p.label(969, yy+34, label, 22, TEXT)
    p.label(967, 473, "FULL BOARDS", 20, DIM, "mono")
    wins = [sum(g["score"] == 252 for g in data[k]) for k in (0, 241)]
    p.label(967, 516, f"{wins[0]}  →  {wins[1]}", 31, TEXT, "heavy")
    return p.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stills", action="store_true")
    parser.add_argument("--chart", action="store_true")
    parser.add_argument("--long", action="store_true", help="Render the current controller's long browser run")
    args = parser.parse_args()
    if args.long:
        run = trace(0, "long")
        cover(run["games"][1]).save(OUT / "cover.png")
        frame(run, run["last"]).save(OUT / "long.png")
        animate(run, OUT / "long.gif")
        raise SystemExit(0)
    survival().save(OUT / "survival.png")
    if args.chart:
        raise SystemExit(0)
    live = trace(0, "transfer")
    sim = trace(SEED)
    if args.stills:
        for name, data in (("tracking", live), ("policies", sim)):
            frame(data, data["last"]).save(OUT / (name+".png"))
    else:
        animate(live, OUT / "transfer.gif")
        animate(sim, OUT / "comparison.gif")
