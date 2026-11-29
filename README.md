# Monogram Digitizer

Turns a picture (logo, crest, line art) and/or monogram initials into an
embroidery machine file: **DST** (Tajima/industrial), **PES** (Brother, Baby Lock),
**JEF** (Janome), **EXP** (Melco, Bernina), **VP3** (Husqvarna Viking, Pfaff) or **XXX** (Singer).
Each job also produces a stitch preview, a thread-density map and a production report
(stitch count, sew time, thread per colour, colour sequence, hoop fit, warnings).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# Web app (for staff taking orders)
python -m monogram_digitizer.web.app                # open http://127.0.0.1:5000

# Command line
python -m monogram_digitizer -t AJB --layout three --letter-height 25 --frame circle -f dst -f pes -o output
python -m monogram_digitizer -i samples/crest.jpg --width 55 -t "Brown" --layout text \
       --letter-height 12 --fabric towel --needles 6 -f dst -o output

pytest   # 18 tests, including re-reading every exported format
```

## How it works

| Stage | Module | What happens |
|---|---|---|
| 1. Load & clean | `imaging.py` | Background removed (transparency, or border colour flood-fill so enclosed shapes survive), cropped, scaled to real mm, edge-preserving denoise |
| 2. Colour reduction | `imaging.py`, `threads.py` | k-means in CIELAB, anti-aliasing "halo" colours folded back into their neighbours, each colour matched to the nearest thread (ΔE) |
| 3. Lettering | `lettering.py` | Single / three-letter (First **LAST** Middle) / text layouts from any TTF; circle, diamond, square frames as true satin columns |
| 4. Vectorise | `planner.py` | Regions traced to polygons (with holes) in mm |
| 5. Stitch type | `planner.py` | Mean stroke width (2·area/perimeter): < 1 mm running, ≤ 7 mm satin, larger tatami fill |
| 6. Stitch generation | `stitches.py` | Tatami with staggered brick pattern, satin with per-stroke angle (letters are split by stroke direction so curves stitch radially), split satin for long spans, edge-walk / zig-zag / perpendicular underlay, pull compensation |
| 7. Sequencing | `planner.py`, `export.py` | Nearest-neighbour ordering, tie-in/tie-off locks, trims for jumps > 2.5 mm, max stitch length 7 mm, colour changes |
| 8. Export & QA | `export.py`, `pipeline.py` | Machine files via pyembroidery, preview render, density map, hoop/needle checks, JSON report |

## Fabric presets (`config.py`)

`standard` (woven), `knit` (lighter, more pull compensation), `towel` (denser, zig-zag underlay,
triple running stitch so it sits on the pile), `light` (silk/fine), `heavy` (denim/canvas/caps).
These are starting values: **tune them after test stitch-outs on your own machines.**

## Your thread brand

The built-in palette uses generic shade names (T001…). Load your stock chart as JSON with
`--palette my_threads.json`:

```json
[{"code": "1801", "name": "Snow White", "hex": "#FFFFFF"}, {"code": "1842", "name": "Navy", "hex": "#1F2A44"}]
```

## Fonts

Uses a bold serif found on the system (Liberation Serif / DejaVu Serif / Times) or any `--font file.ttf`.
Check the font licence permits embroidery/commercial use before selling designs made with it.

## Known limitations (prototype)

- Photos are posterised into flat colour areas; this is not photo-stitch.
- Lettering is digitised from font outlines. It is good at 10 mm+ cap height; below ~8 mm,
  professionally pre-digitised embroidery fonts give crisper results.
- No interactive editing yet (stitch angles, order, per-shape overrides).
- Thread usage and sew time are estimates.
- The web app has no login and keeps job files on disk; put it behind authentication and add
  cleanup before exposing it beyond the shop network.

Always sew a test piece on the target fabric before a production run.
