import base64
import io
import os
import re

# 限制單執行緒，避免 ddddocr 在 Render 512MB 免費版吃爆記憶體重啟
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ddddocr
import requests
from fastapi import FastAPI
from PIL import Image, ImageEnhance, ImageOps
from pydantic import BaseModel

app = FastAPI()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL_OVERRIDE = os.getenv("GEMINI_MODEL", "").strip()
_CACHED_VALID_MODEL = ""

# 保留單一 ddddocr 實例供純 ddddocr 模式或 AI 備援使用
ocr = ddddocr.DdddOcr(show_ad=False)


class OcrReq(BaseModel):
    image: str
    engine: str = "ai"  # "ai" (優先 Gemini + ddddocr 備援) 或 "ddddocr" (純 ddddocr)


def clean_code(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", text or "").upper()[:4]


def preprocess_image(b64: str) -> str:
    """轉灰階、放大 2.5 倍並拉高對比，降低高鐵驗證碼干擾線影響"""
    try:
        img_bytes = base64.b64decode(b64)
        img = Image.open(io.BytesIO(img_bytes)).convert("L")
        w, h = img.size
        img = img.resize((int(w * 2.5), int(h * 2.5)), Image.Resampling.LANCZOS)
        img = ImageOps.autocontrast(img, cutoff=2)
        img = ImageEnhance.Contrast(img).enhance(1.8)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception:
        return b64


def get_valid_gemini_model() -> str:
    """自動向 API 查詢目前金鑰可用的最新 Flash 模型，避免寫死舊代號造成 404"""
    global _CACHED_VALID_MODEL
    if GEMINI_MODEL_OVERRIDE:
        return GEMINI_MODEL_OVERRIDE
    if _CACHED_VALID_MODEL:
        return _CACHED_VALID_MODEL
    if not GEMINI_API_KEY:
        return ""

    try:
        r = requests.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}",
            timeout=5
        )
        if r.status_code == 200:
            models = r.json().get("models", [])
            valid = [
                m.get("name", "")
                for m in models
                if "generateContent" in m.get("supportedGenerationMethods", [])
            ]
            # 優先挑最新版的 flash 模型（排除 tts/image/audio/embedding/live）
            flash_models = [
                m for m in valid
                if "flash" in m.lower()
                and not any(x in m.lower() for x in ["tts", "image", "audio", "embedding", "live"])
            ]
            # 依名稱倒序排列，優先拿到最新版本（如 3.8 / 3.5 / 3.0）
            flash_models.sort(reverse=True)
            chosen = flash_models[0] if flash_models else (valid[0] if valid else "")
            if chosen:
                _CACHED_VALID_MODEL = chosen.replace("models/", "")
                print("Resolved Gemini model:", _CACHED_VALID_MODEL)
                return _CACHED_VALID_MODEL
    except Exception as e:
        print("Resolve model error:", e)

    return "gemini-3.5-flash-lite"


def solve_with_gemini(b64: str) -> tuple[str, str]:
    """回傳 (辨識結果, 錯誤原因或空字串)"""
    global _CACHED_VALID_MODEL
    if not GEMINI_API_KEY:
        return "", "Missing GEMINI_API_KEY"

    model_name = get_valid_gemini_model()
    processed_b64 = preprocess_image(b64)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"

    payload = {
        "contents": [{
            "parts": [
                {
                    "text": (
                        "This is a Taiwan High Speed Rail (THSRC) 4-character alphanumeric CAPTCHA image with crossing noise lines. "
                        "Ignore the thin background lines and read the 4 bold characters from left to right. "
                        "Distinguish carefully between 2/Z, 5/S, 6/G, 8/B, 9/Q, and D/0. "
                        "Output ONLY the 4 uppercase letters or digits, nothing else."
                    )
                },
                {
                    "inline_data": {
                        "mime_type": "image/png",
                        "data": processed_b64
                    }
                }
            ]
        }],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 64,
            "thinkingConfig": {
                "thinkingBudget": 0
            }
        }
    }

    try:
        r = requests.post(url, json=payload, timeout=7)
        data = r.json()
        if r.status_code != 200 or "error" in data:
            _CACHED_VALID_MODEL = ""  # 清除快取以便下次重抓
            err = data.get("error", {})
            err_msg = f"HTTP {r.status_code}: {err.get('message', r.text[:120])}"
            print("Gemini API Error:", err_msg)
            return "", err_msg

        raw = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
        code = clean_code(raw)
        if len(code) == 4:
            return code, ""
        return "", f"Invalid length ({code})"
    except Exception as e:
        print("Gemini Exception:", e)
        return "", str(e)


def solve_with_ddddocr(b64: str) -> str:
    try:
        img_bytes = base64.b64decode(b64)
        raw = ocr.classification(img_bytes)
        return clean_code(raw)
    except Exception as e:
        print("ddddocr Exception:", e)
        return ""


@app.get("/")
def health():
    return {
        "status": "ok",
        "ddddocr": True,
        "gemini_configured": bool(GEMINI_API_KEY),
        "active_gemini_model": get_valid_gemini_model() if GEMINI_API_KEY else ""
    }


@app.post("/ocr")
def ocr_captcha(req: OcrReq):
    b64 = (req.image or "").split(",")[-1].strip()
    if not b64:
        return {"code": "", "result": "", "used": "none", "error": "Empty image"}

    engine = (req.engine or "ai").lower().strip()

    if engine == "ddddocr":
        code = solve_with_ddddocr(b64)
        return {"code": code, "result": code, "used": "ddddocr"}

    # engine == "ai"：優先走 Gemini，若失敗則自動退回 ddddocr 備援
    code, gemini_err = solve_with_gemini(b64)
    if len(code) == 4:
        return {"code": code, "result": code, "used": "gemini"}

    fallback_code = solve_with_ddddocr(b64)
    return {
        "code": fallback_code,
        "result": fallback_code,
        "used": "ddddocr_fallback",
        "gemini_error": gemini_err
    }
