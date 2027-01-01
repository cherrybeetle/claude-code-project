"""Download the Google Fonts that the title experiment (py/test_title.py) compares.
The two weights of Josefin Sans used by the finished edit are already in fonts/, so the render does not need this.
  python3 py/fetch_fonts.py [output folder, default: fonts]"""
import os, re, subprocess, sys
out = sys.argv[1] if len(sys.argv) > 1 else "fonts"
os.makedirs(out, exist_ok=True)
FAMILIES = ["Cormorant+Garamond:ital,wght@0,300;0,400;1,300;1,400", "Josefin+Sans:wght@100;200;300;400", "Bodoni+Moda:ital,opsz,wght@0,6..96,400;1,6..96,400",
            "Montserrat:wght@200;300;400;500", "Italiana", "Playfair+Display:ital,wght@0,400;1,400"]
for fam in FAMILIES:
    name = fam.split(":")[0].replace("+", "")
    css = subprocess.run(["curl", "-sS", "-m", "30", f"https://fonts.googleapis.com/css2?family={fam}&display=swap"], capture_output=True, text=True, check=True).stdout
    found = 0
    for m in re.finditer(r"font-style:\s*(\w+);\s*font-weight:\s*(\d+);.*?url\((https://fonts\.gstatic\.com/[^)]+)\)", css, re.S):
        style, wght, url = m.groups()
        path = f"{out}/{name}-{wght}{'i' if style == 'italic' else ''}.{url.rsplit('.', 1)[-1]}"
        if not os.path.exists(path):
            subprocess.run(["curl", "-sS", "-m", "60", "-o", path, url], check=True)
        print(path, os.path.getsize(path)); found += 1
    assert found, f"no font files listed for {name}"
