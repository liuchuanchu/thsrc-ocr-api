import base64
import io
import re
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
import ddddocr

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ocr = ddddocr.DdddOcr(beta=True, show_ad=False)


class OcrRequest(BaseModel):
    image: str


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/ocr")
def recognize(req: OcrRequest):
    raw_b64 = req.image.strip()
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]

    img_bytes = base64.b64decode(raw_b64)
    with Image.open(io.BytesIO(img_bytes)) as im:
        im = im.convert("RGB")
        w, h = im.size
        if w > 0 and h > 0:
            im = im.resize((w * 2, h * 2), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        processed_bytes = buf.getvalue()

    text = ocr.classification(processed_bytes) or ""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    return {"result": cleaned}
