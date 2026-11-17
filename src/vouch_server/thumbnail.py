from __future__ import annotations

import io

from PIL import Image, ImageOps

SIZE = (400, 400)


def make_thumbnail(image_bytes: bytes) -> bytes:
    """400x400 centre-cropped JPEG. Raises ``OSError``/``ValueError`` for unreadable images."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        thumb = ImageOps.fit(img, SIZE)
        out = io.BytesIO()
        thumb.save(out, format="JPEG", quality=82)
        return out.getvalue()
