"""QR code for the project page, in the style of the demo QR codes.

    python figures/make_qr.py

Deck ink (#242421) on white, rounded modules, square finder patterns, error correction M.
Writes figures/qr_project_page.png and checks that it decodes.
"""
from pathlib import Path

import cv2
import numpy as np
import qrcode
from qrcode.image.styledpil import StyledPilImage
from qrcode.image.styles.colormasks import SolidFillColorMask
from qrcode.image.styles.moduledrawers.pil import RoundedModuleDrawer, SquareModuleDrawer

URL = "https://manhducdo249vn.github.io/muon-tail/"
OUT = Path(__file__).resolve().parent / "qr_project_page.png"

qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=36, border=2)
qr.add_data(URL)
qr.make(fit=True)
img = qr.make_image(image_factory=StyledPilImage, module_drawer=RoundedModuleDrawer(radius_ratio=0.5),
                    eye_drawer=SquareModuleDrawer(), color_mask=SolidFillColorMask(back_color=(255, 255, 255), front_color=(0x24, 0x24, 0x21)))
img = img.convert("RGB")
img.save(OUT)
text, _, _ = cv2.QRCodeDetector().detectAndDecode(np.array(img))
assert text == URL, text
small = np.array(img.resize((160, 160)))
assert cv2.QRCodeDetector().detectAndDecode(small)[0] == URL
print(OUT, img.size, "version", qr.version, "decodes at full size and at 160 px")
