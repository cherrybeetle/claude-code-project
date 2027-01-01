import sys, numpy as np, cv2
sys.path.insert(0, "py")
from core import *
from fx import *
F = "fonts/"
base = grade(warp("9283", 236, WIN["W"]))
variants = {
 "A": [dict(text="HAPPY NEW YEAR", font=F + "Montserrat-300.ttf", size=30, tracking=0.55, y=300),
       dict(text="2027", font=F + "CormorantGaramond-300.ttf", size=250, tracking=0.05, y=500)],
 "B": [dict(text="HAPPY NEW YEAR", font=F + "JosefinSans-300.ttf", size=34, tracking=0.5, y=300),
       dict(text="2027", font=F + "JosefinSans-100.ttf", size=250, tracking=0.10, y=505)],
 "C": [dict(text="HAPPY NEW YEAR", font=F + "Montserrat-300.ttf", size=30, tracking=0.55, y=300),
       dict(text="2027", font=F + "BodoniModa-400.ttf", size=220, tracking=0.04, y=495)],
 "D": [dict(text="HAPPY NEW YEAR", font=F + "Italiana-400.ttf", size=40, tracking=0.38, y=300),
       dict(text="2027", font=F + "Italiana-400.ttf", size=240, tracking=0.06, y=500)],
 "E": [dict(text="Happy New Year", font=F + "CormorantGaramond-300i.ttf", size=104, tracking=0.0, y=330),
       dict(text="2027", font=F + "Montserrat-200.ttf", size=64, tracking=0.9, y=440, dx=28)],
 "F": [dict(text="Happy New Year", font=F + "PlayfairDisplay-400i.ttf", size=88, tracking=0.0, y=330),
       dict(text="2 0 2 7", font=F + "Montserrat-300.ttf", size=40, tracking=0.6, y=430, dx=12)],
}
tiles = []
for k, lines in variants.items():
    x = comp_text(base.copy(), text_mask(lines))
    img = (np.clip(x, 0, 1) * 255).astype(np.uint8)[:1100]
    cv2.putText(img, k, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (120, 255, 120), 3, cv2.LINE_AA)
    tiles.append(cv2.resize(img, (648, 660), interpolation=cv2.INTER_AREA))
cv2.imwrite("preview/title_opts1.jpg", np.hstack(tiles[:3]), [cv2.IMWRITE_JPEG_QUALITY, 90])
cv2.imwrite("preview/title_opts2.jpg", np.hstack(tiles[3:]), [cv2.IMWRITE_JPEG_QUALITY, 90])
