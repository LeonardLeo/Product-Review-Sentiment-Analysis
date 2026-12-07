from pathlib import Path
from PIL import Image
from io import BytesIO
import base64
for p in sorted(Path("results").glob("*.png")):
    with Image.open(p) as img:
        img.thumbnail((1000,700));b=BytesIO();img.convert("RGB").save(b,format="JPEG",quality=80)
        s=base64.b64encode(b.getvalue()).decode()
        for i in range(0,len(s),6000):print(f"CHART_{p.stem}_{i//6000} "+s[i:i+6000])
