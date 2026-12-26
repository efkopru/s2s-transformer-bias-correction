# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Write the author's credit below a figure and into its file.

A figure is often copied without its page, so the line says whose work it is and where it comes from. It stands in a
strip of its own under the figure: nothing in the figure moves or is covered. A second run changes nothing.
"""
import os

import matplotlib
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

AUTHOR = "Esad Kopru"
CREDIT = "© 2026 Esad Kopru, CC BY 4.0, github.com/efkopru/s2s-transformer-bias-correction"
FIELDS = {"Author": AUTHOR, "Copyright": "© 2026 Esad Kopru, CC BY 4.0", "Source": "https://github.com/efkopru/s2s-transformer-bias-correction"}
FONT = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")


def add_credit(path, title, data=""):
    """Add the line to a saved PNG; `data` names whose data the figure shows."""
    with Image.open(path) as figure:
        figure.load()
    if figure.info.get("Author") == AUTHOR:
        return
    mode = "RGBA" if figure.mode in ("RGBA", "LA", "P") else "RGB"
    figure_dpi = figure.info.get("dpi")
    software = figure.info.get("Software")
    figure = figure.convert(mode)
    ground = figure.getpixel((0, figure.height - 1))
    line = CREDIT + (f". Data: {data}" if data else "")
    size, margin = max(10, round(figure.width * 0.0105)), max(8, round(figure.width * 0.018))
    font = ImageFont.truetype(FONT, size)
    while font.getlength(line) > figure.width - 2 * margin and size > 7:
        size -= 1
        font = ImageFont.truetype(FONT, size)
    strip = round(size * 2.2)
    signed = Image.new(mode, (figure.width, figure.height + strip), ground)
    signed.paste(figure, (0, 0))
    ImageDraw.Draw(signed).text((margin, figure.height + strip / 2), line, font=font, fill=(91, 99, 107), anchor="lm")
    fields = PngImagePlugin.PngInfo()
    for key, value in dict(FIELDS, Title=title, **({"Software": software} if software else {})).items():
        fields.add_text(key, value)
    signed.save(path, pnginfo=fields, optimize=True, **({"dpi": figure_dpi} if figure_dpi else {}))
