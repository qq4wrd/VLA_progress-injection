"""VLM critic server for Alternative B (training-free in-context progress tracking).

Runs Qwen2.5-VL-3B-Instruct in its own process/venv (transformers>=4.50) and
exposes a small HTTP API so the OpenVLA-OFT eval (transformers 4.40.1) can query
it without a dependency conflict.

Endpoints
---------
GET  /health -> {"status": "ok", "model": ...}
POST /plan   -> decompose a task into an ordered list of atomic LIBERO-style steps
POST /track  -> given the plan + current image, report which steps are done and
                what the next not-yet-done step is

Run (example — GPU 4 for Qwen; VLA eval uses another GPU):
    CUDA_VISIBLE_DEVICES=4 HF_HOME=/path/to/hf_cache \
    python vlm_critic_server.py --host 127.0.0.1 --port 8000
"""

import argparse
import base64
import io
import json
import re
from typing import List, Optional

import torch
import uvicorn
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

app = FastAPI()

# Globals populated at startup.
_MODEL = None
_PROCESSOR = None


# ---------------------------------------------------------------------------
# Request/response schemas
# ---------------------------------------------------------------------------

class PlanRequest(BaseModel):
    task: str
    image_b64: Optional[str] = None
    max_new_tokens: int = 256


class PlanResponse(BaseModel):
    plan: List[str]
    raw: str


class TrackRequest(BaseModel):
    plan: List[str]
    image_b64: str
    ref_image_b64: Optional[str] = None  # episode-start reference (counting delta)
    task: Optional[str] = None
    n_total: Optional[int] = None
    max_new_tokens: int = 192


class TrackResponse(BaseModel):
    k: int                   # completed repetition count (0..N), primary output
    done: List[int]          # legacy: [1..k] for logging
    next_step: str           # diagnostic only
    next_index: int          # diagnostic only
    raw: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decode_image(image_b64: str) -> Image.Image:
    raw = base64.b64decode(image_b64)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _generate(messages, max_new_tokens: int) -> str:
    """Run a single chat-style generation and return the decoded text."""
    text = _PROCESSOR.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    # Collect images from the messages (PIL objects are supported directly).
    image_inputs = []
    for m in messages:
        for c in m.get("content", []):
            if isinstance(c, dict) and c.get("type") == "image":
                image_inputs.append(c["image"])

    inputs = _PROCESSOR(
        text=[text],
        images=image_inputs if image_inputs else None,
        padding=True,
        return_tensors="pt",
    ).to(_MODEL.device)

    with torch.no_grad():
        generated = _MODEL.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False
        )
    trimmed = generated[:, inputs.input_ids.shape[1]:]
    out = _PROCESSOR.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return out.strip()


def _extract_json(text: str):
    """Best-effort extraction of the outermost JSON value from model output.

    Picks whichever of ``{`` / ``[`` appears FIRST so that an object containing
    an inner array (e.g. {"done": [2, 3], ...}) is parsed as the object rather
    than the inner array.
    """
    # Strip markdown fences.
    text = re.sub(r"```(?:json)?", "", text)
    obj_start = text.find("{")
    arr_start = text.find("[")
    candidates = []
    if obj_start != -1:
        candidates.append((obj_start, "{", "}"))
    if arr_start != -1:
        candidates.append((arr_start, "[", "]"))
    candidates.sort(key=lambda c: c[0])  # outermost = earliest opener
    for start, opener, closer in candidates:
        end = text.rfind(closer)
        if end != -1 and end > start:
            blob = text[start : end + 1]
            try:
                return json.loads(blob)
            except Exception:
                continue
    return None


_STEP_LINE_RE = re.compile(r"^\s*(?:\d+[.)]|[-*])\s*(.+?)\s*$")


def _fallback_plan_lines(text: str) -> List[str]:
    """If JSON parse fails, recover steps from numbered/bulleted lines."""
    steps = []
    for line in text.splitlines():
        m = _STEP_LINE_RE.match(line)
        if m:
            steps.append(m.group(1).strip().strip('"'))
    return steps


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_PLAN_SYS = (
    "You are a robot manipulation task planner. You decompose a long task into "
    "an ordered list of simple atomic steps. Each step MUST be a single short "
    "imperative phrased exactly like these templates: 'put the X on the Y', "
    "'put the X in the Y', 'turn on the X', 'turn off the X', 'open the X', "
    "'close the X', 'pick up the X'. Use simple object names (e.g. 'black bowl', "
    "'moka pot', 'stove', 'basket', 'plate', 'cabinet'). Do NOT add explanations."
)

_TRACK_SYS = (
    "You are a robot progress monitor for LIBERO counting tasks. "
    "Count pick-place REPETITIONS newly completed THIS episode. "
    "Each repetition = the robot lifts the object and places it on the target. "
    "The reference image is episode start: layout there counts as k=0 even if "
    "the object already sits on the target. "
    "Compare reference vs current: if the scene shows MORE completed "
    "lift-place cycles (e.g. bowl lifted off and placed again, or clear "
    "progress toward the next repetition), increase k. "
    "Do not report k=0 for the whole episode if visible progress occurred. "
    "If torn between k and k+1, prefer k+1 when placement clearly finished; "
    "prefer k when the robot is still grasping or mid-motion."
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID, "device": str(_MODEL.device)}


@app.post("/plan", response_model=PlanResponse)
def plan(req: PlanRequest):
    content = []
    if req.image_b64:
        content.append({"type": "image", "image": _decode_image(req.image_b64)})
    content.append({
        "type": "text",
        "text": (
            f"The robot must accomplish this task: \"{req.task}\".\n"
            "Break it into an ordered list of atomic steps following the required "
            "templates. Output ONLY a JSON list of step strings, e.g. "
            '["put the moka pot on the stove", "turn on the stove"].'
        ),
    })
    messages = [
        {"role": "system", "content": [{"type": "text", "text": _PLAN_SYS}]},
        {"role": "user", "content": content},
    ]
    raw = _generate(messages, req.max_new_tokens)
    parsed = _extract_json(raw)
    if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
        steps = [s.strip() for s in parsed if s.strip()]
    else:
        steps = _fallback_plan_lines(raw)
    return PlanResponse(plan=steps, raw=raw)


def _parse_repetition_k(parsed, n_total: int) -> int:
    """Parse completed repetition count from VLM JSON (``k`` preferred)."""
    if n_total <= 0:
        return 0
    if isinstance(parsed, dict):
        for key in ("k", "completed", "count", "repetitions"):
            if key in parsed:
                try:
                    return max(0, min(int(parsed[key]), n_total))
                except Exception:
                    pass
        d = parsed.get("done", [])
        if isinstance(d, list):
            done_set = set()
            for x in d:
                try:
                    i = int(x)
                    if 1 <= i <= n_total:
                        done_set.add(i)
                except Exception:
                    pass
            k = 0
            for i in range(1, n_total + 1):
                if i in done_set:
                    k = i
                else:
                    break
            return k
    if isinstance(parsed, (int, float)):
        try:
            return max(0, min(int(parsed), n_total))
        except Exception:
            pass
    return 0


@app.post("/track", response_model=TrackResponse)
def track(req: TrackRequest):
    n_total = int(req.n_total) if req.n_total else len(req.plan)
    numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(req.plan))
    task_line = f'Task: "{req.task}".\n' if req.task else ""
    content = []
    if req.ref_image_b64:
        content.append({"type": "image", "image": _decode_image(req.ref_image_b64)})
        content.append({
            "type": "text",
            "text": (
                "Reference image (episode start, after objects settled). "
                "No repetitions were completed yet — ignore any goal-like "
                "layout here when counting k."
            ),
        })
    content.append({"type": "image", "image": _decode_image(req.image_b64)})
    content.append({
        "type": "text",
        "text": (
            task_line
            + f"The plan has {n_total} step(s):\n" + numbered + "\n\n"
            "Compare reference (if given) to the current image. "
            "Count repetitions completed SINCE episode start (reference = 0). "
            "If current shows more finished lift-place cycles than reference, "
            f"set k>0. Output ONLY JSON: {{\"k\": <integer 0..{n_total}>}}."
        ),
    })
    messages = [
        {"role": "system", "content": [{"type": "text", "text": _TRACK_SYS}]},
        {"role": "user", "content": content},
    ]
    raw = _generate(messages, req.max_new_tokens)
    parsed = _extract_json(raw)

    prefix_k = _parse_repetition_k(parsed, n_total)
    done = list(range(1, prefix_k + 1)) if prefix_k else []

    next_index = prefix_k + 1 if prefix_k < n_total else 0
    next_step = req.plan[prefix_k] if prefix_k < n_total else ""

    return TrackResponse(
        k=prefix_k, done=done, next_step=next_step, next_index=next_index, raw=raw
    )


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

def load_model(load_in_4bit: bool):
    global _MODEL, _PROCESSOR
    kwargs = dict(torch_dtype=torch.bfloat16, device_map="cuda:0")
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
    _MODEL = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, **kwargs)
    _MODEL.eval()
    _PROCESSOR = AutoProcessor.from_pretrained(MODEL_ID)
    print(f"[vlm_critic_server] loaded {MODEL_ID} on {_MODEL.device} (4bit={load_in_4bit})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--load_in_4bit", action="store_true")
    args = parser.parse_args()

    load_model(args.load_in_4bit)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
