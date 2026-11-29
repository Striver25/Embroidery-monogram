"""Generate sample artwork for testing (a simple crest on a white background)."""
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
W = 800
img = Image.new("RGB", (W, W), "white")
d = ImageDraw.Draw(img)
shield = [(150, 120), (650, 120), (650, 420), (400, 700), (150, 420)]
d.polygon(shield, fill="#7A1C2E")                      # burgundy body
d.line(shield + [shield[0]], fill="#D4A017", width=22)  # gold border
cx, cy, R, r = 400, 360, 170, 70
star = [(cx + (R if i % 2 == 0 else r) * math.sin(i * math.pi / 5),
         cy - (R if i % 2 == 0 else r) * math.cos(i * math.pi / 5)) for i in range(10)]
d.polygon(star, fill="#F3EBD9")                         # cream star
d.line([(230, 600), (330, 520)], fill="#1E4D2B", width=8)   # thin green sprigs
d.line([(570, 600), (470, 520)], fill="#1E4D2B", width=8)
img = img.filter(ImageFilter.GaussianBlur(1.2))          # simulate a slightly soft scan
img.save(out / "crest.jpg", quality=88)
print(out / "crest.jpg")
