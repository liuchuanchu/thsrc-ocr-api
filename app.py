import base64
import os
import re

# 限制 ONNX / OpenBLAS 單執行緒，大幅降低 Render 512MB 免費方案啟動與推論時的記憶體峰值
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ddddocr
import requests
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

# 只初始化一個 ddddocr 實例，避免雙模型吃爆 512MB 記憶體
ocr = ddddocr.DdddOcr(show_ad=False)


class OcrReq(BaseModel):
    image: str
    engine: str = "ai"  # "ai" (優先 Gemini，失敗自動退回 ddddocr) 或 "ddddocr" (純 ddddocr)


def clean_code(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", text or "").upper()[:4]


def solve_with_gemini(b64: str) -> str:
    if not GEMINI_API_KEY:
        return ""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{
            "parts": [
                {
                    "text": "Read the 4-character alphanumeric CAPTCHA code in this image. Return ONLY the 4 uppercase letters or digits with no spaces or punctuation."
                },
                {
                    "inline_data": {
                        "mime_type": "image/png",
                        "data": b64
                    }
                }
            ]
        }],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 16
        }
    }
    try:
        r = requests.post(url, json=payload, timeout=6)
        data = r.json()
        raw = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
        code = clean_code(raw)
        return code if len(code) == 4 else ""
    except Exception:
        return ""


def solve_with_ddddocr(b64: str) -> str:
    try:
        img_bytes = base64.b64decode(b64)
        raw = ocr.classification(img_bytes)
        return clean_code(raw)
    except Exception:
        return ""


@app.get("/")
def health():
    return {
        "status": "ok",
        "ddddocr": True,
        "gemini_configured": bool(GEMINI_API_KEY)
    }


@app.post("/ocr")
def ocr_captcha(req: OcrReq):
    b64 = (req.image or "").split(",")[-1].strip()
    if not b64:
        return {"code": "", "result": "", "used": "none"}

    engine = (req.engine or "ai").lower().strip()

    if engine == "ddddocr":
        code = solve_with_ddddocr(b64)
        return {"code": code, "result": code, "used": "ddddocr"}

    # engine == "ai"：優先走 Gemini，若沒拿到 4 碼則自動用 ddddocr 備援
    code = solve_with_gemini(b64)
    if len(code) == 4:
        return {"code": code, "result": code, "used": "gemini"}

    fallback_code = solve_with_ddddocr(b64)
    return {"code": fallback_code, "result": fallback_code, "used": "ddddocr_fallback"}
