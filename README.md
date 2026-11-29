# Monogram Digitizer

Turns a picture (logo, crest, line art, or a **photo**) and/or monogram initials into an
embroidery machine file: **DST** (Tajima/industrial), **PES** (Brother, Baby Lock),
**JEF** (Janome), **EXP** (Melco, Bernina), **VP3** (Husqvarna Viking, Pfaff) or **XXX** (Singer).
Each job also produces a stitch preview, a thread-density map and a production report
(stitch count, sew time, thread per colour, colour sequence, hoop fit, warnings) and an
**operator worksheet** with the needle set-up.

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

# Photo (realistic photo stitch) on the Tajima JCS-T1201 (default machine: DST, 12 needles)
python -m monogram_digitizer -i portrait.jpg --mode photo --width 90 --colors 10 \
       --photo-shape oval -t "Grandma Rose" --layout text --letter-height 10 --hoop round-18cm -o output

# Another machine: --machine sets format and needle count
python -m monogram_digitizer -t AJB --machine brother -o output

pytest   # 38 tests, including re-reading every exported format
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

## Photo stitch (`photo.py`)

Photos are not posterised. They are stitched the way commercial "photo stitch" works:

1. **Enhance**: local contrast (CLAHE) and gentle sharpening.
2. **Pick threads**: greedy selection from your thread chart. Start from the darkest and
   lightest tones, then repeatedly add the thread that most reduces the picture's colour error.
3. **Mix**: every point is expressed as a blend of its best *pair* of threads (e.g. 70 % Skin Medium
   + 30 % Brown). Mixing very different threads (orange + blue = grey) is penalised because it
   looks speckled up close.
4. **Dithered rows**: all threads share one grid of rows at one angle. Each row has a dither
   threshold, and the thread whose share covers that threshold sews that stretch of the row.
   Result: a single, even layer of thread (no stacking, no stiff patches) whose colours blend
   optically into gradients and skin tones.
5. **Clean travel**: connectors longer than 1.4 mm are trimmed instead of sewn (`clean`), or
   up to 2.5 mm are sewn (`fast`, ~half the trims, slight visible connectors).

Options: `--photo-shape` rectangle / oval / circle / cutout (background removed),
`--fabric-color #FFFFFF` (highlights left unstitched so the garment shows through: fewer stitches),
`--photo-angle` (row direction), `--photo-detail` (extra running stitch on strong dark edges).
`--mode auto` (default) detects whether a picture is a photo or flat artwork.

**Tips for good results:** use a well-lit photo with the subject filling the frame. Faces need
size: aim for at least ~40 mm face height. Photo stitch has many trims (shown in the report and
sew-time estimate); a multi-needle machine with automatic trimmers is recommended.

## Tajima JCS-T1201 / DST

The default machine preset is the **Tajima JCS-T1201** (12 needles, 1 head): DST output, 12 needles,
round tubular hoops (default `round-15cm`). Other presets: `multi-needle-dst`, `brother`, `janome`,
`melco-bernina`, `husqvarna-pfaff`, `singer` (`--machine`, or the Machine menu in the web app).

Round hoops are checked by the design's diagonal (its corners must clear the ring). Usable diameter
is assumed to be nominal minus 20 mm; adjust `HOOPS` in `config.py` to match your actual frames.
In photo designs, needles are reserved for the monogram/frame thread so the job never needs a
mid-design re-thread.

DST is the default output. Trims are written as the standard 3-jump trim code and each thread
change as a colour stop; the design name is written to the DST label (`LA:`, 16 characters).
**DST files carry no thread colours**, so every job also produces `<name>-worksheet.txt` listing
which thread goes on which needle and the needle sequence per stop. Threads are assigned to
needles in order of first use; photo thread counts are capped at your needle count.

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

- Photo stitch resolution is limited by thread (0.4 mm rows): small faces lose likeness. Go bigger.
- Photo stitch can need 500–1,300 trims; check the sew-time estimate before quoting a price.
- Lettering is digitised from font outlines. It is good at 10 mm+ cap height; below ~8 mm,
  professionally pre-digitised embroidery fonts give crisper results.
- No interactive editing yet (stitch angles, order, per-shape overrides).
- Thread usage and sew time are estimates.
- The web app has no login and keeps job files on disk; put it behind authentication and add
  cleanup before exposing it beyond the shop network.

Always sew a test piece on the target fabric before a production run.
