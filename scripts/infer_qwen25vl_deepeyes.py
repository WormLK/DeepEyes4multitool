#!/usr/bin/env python3
"""Run local Qwen2.5-VL inference on DeepEyes parquet data.

This script does not require a vLLM/OpenAI-compatible server. It loads the
local HuggingFace model directly and follows the DeepEyes prompt/tool-call
format used by eval/eval_vstar.py and eval/eval_hrbench.py.

Examples:
    conda activate deepeyes
    cd /data00/users/wanglikun/ProjWormLK/DeepEyes

    # Smoke test a few samples from local datas/*.parquet.
    python scripts/infer_qwen25vl_deepeyes.py --limit 4

    # Run a specific parquet file.
    python scripts/infer_qwen25vl_deepeyes.py \
      --data-file datas/data_0.1.2_visual_toolbox_v2.parquet \
      --output outputs/qwen25vl_vstar_predictions.jsonl \
      --limit -1
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = REPO_ROOT.parent / "MODEL_ZOO" / "Qwen" / "Qwen2.5-VL-7B-Instruct"
DEFAULT_DATA_DIR = REPO_ROOT / "datas"
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "qwen25vl_deepeyes_predictions.jsonl"

IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28

SYSTEM_PROMPT = """You are a helpful assistant.

# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type":"function","function":{"name":"image_zoom_in_tool","description":"Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label.","parameters":{"type":"object","properties":{"bbox_2d":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,"description":"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner."},"label":{"type":"string","description":"The name or label of the object in the specified bounding box (optional)."}},"required":["bbox"]}}}
</tools>

# How to call a tool
Return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

**Example**:  
<tool_call>  
{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [10, 20, 100, 200], "label": "the apple on the desk"}}  
</tool_call>"""

USER_PROMPT = (
    "\nThink first, call **image_zoom_in_tool** if needed, then answer. "
    "Format strictly as:  <think>...</think>  <tool_call>...</tool_call> "
    "(if tools needed)  <answer>...</answer> "
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Qwen2.5-VL local inference on DeepEyes parquet data."
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--data-file",
        type=Path,
        action="append",
        default=[],
        help="Parquet file to infer. Can be passed multiple times. Default: all *.parquet under --data-dir.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--limit",
        type=int,
        default=8,
        help="Maximum number of samples to process across all files. Use -1 for all rows.",
    )
    parser.add_argument("--offset", type=int, default=0, help="Skip the first N matching samples.")
    parser.add_argument(
        "--split",
        action="append",
        default=[],
        help="Only process rows with extra_info.split equal to this value. Can repeat. Default: no split filter.",
    )
    parser.add_argument(
        "--data-source",
        action="append",
        default=[],
        help="Only process rows with this data_source. Can repeat. Default: no source filter.",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, etc.")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "float16", "bfloat16", "float32"),
        help="Model dtype. Default uses bfloat16 on CUDA and float32 on CPU.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no-agent-tools",
        action="store_true",
        help="Disable image_zoom_in_tool execution; do one direct generation per sample.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        return torch.device("cuda:0")
    return torch.device(device)


def resolve_dtype(dtype: str, device: torch.device):
    if dtype == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype]


def load_model(model_path: Path, device: torch.device, dtype: torch.dtype, trust_remote_code: bool):
    try:
        from transformers import AutoModelForImageTextToText

        model_cls = AutoModelForImageTextToText
    except ImportError:
        from transformers import AutoModelForVision2Seq

        model_cls = AutoModelForVision2Seq

    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    model = model_cls.from_pretrained(
        model_path,
        torch_dtype=dtype,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    model.to(device)
    model.eval()
    return model, processor


def iter_data_files(args: argparse.Namespace) -> list[Path]:
    if args.data_file:
        return [path.expanduser().resolve() for path in args.data_file]
    return sorted(args.data_dir.expanduser().resolve().glob("*.parquet"))


def row_matches(row: dict[str, Any], splits: set[str], sources: set[str]) -> bool:
    if sources and row.get("data_source") not in sources:
        return False
    if splits:
        extra = row.get("extra_info") or {}
        if extra.get("split") not in splits:
            return False
    return True


def iter_rows(files: list[Path], args: argparse.Namespace):
    seen = 0
    yielded = 0
    splits = set(args.split)
    sources = set(args.data_source)
    for data_file in files:
        parquet = pq.ParquetFile(data_file)
        columns = [name for name in parquet.schema_arrow.names if name in {
            "data_source",
            "prompt",
            "images",
            "ability",
            "env_name",
            "reward_model",
            "extra_info",
            "rationale",
        }]
        for batch in parquet.iter_batches(batch_size=1, columns=columns):
            row = batch.to_pylist()[0]
            if not row_matches(row, splits, sources):
                continue
            if seen < args.offset:
                seen += 1
                continue
            if args.limit >= 0 and yielded >= args.limit:
                return
            yield data_file, seen, row
            seen += 1
            yielded += 1


def pil_from_parquet_image(image_item: dict[str, Any]) -> Image.Image:
    if image_item.get("bytes") is not None:
        import io

        image = Image.open(io.BytesIO(image_item["bytes"]))
    elif image_item.get("path"):
        image = Image.open(image_item["path"])
    else:
        raise ValueError("image item has neither bytes nor path")
    return image.convert("RGB")


def extract_first_image(row: dict[str, Any]) -> Image.Image:
    images = row.get("images") or []
    if not images:
        raise ValueError("row has no images")
    return pil_from_parquet_image(images[0])


def normalize_prompt_content(content: str) -> str:
    text = content.replace("<image>", "").strip()
    if USER_PROMPT.strip() not in text:
        text = f"{text}\n{USER_PROMPT}"
    return text


def build_initial_messages(row: dict[str, Any], image: Image.Image) -> list[dict[str, Any]]:
    prompt = row.get("prompt") or []
    user_text = None
    for message in prompt:
        if message.get("role") == "user":
            user_text = message.get("content")
            break
    if not user_text:
        extra = row.get("extra_info") or {}
        question = extra.get("question") or ""
        user_text = f"Question: {question}\n{USER_PROMPT}"

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": normalize_prompt_content(user_text)},
            ],
        },
    ]


def collect_images(messages: list[dict[str, Any]]) -> list[Image.Image]:
    images = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if item.get("type") == "image":
                images.append(item["image"])
    return images


def prepare_inputs(processor, messages: list[dict[str, Any]], device: torch.device):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = collect_images(messages)
    inputs = processor(text=[text], images=images, return_tensors="pt")
    return {key: value.to(device) for key, value in inputs.items()}


def generate_once(model, processor, messages: list[dict[str, Any]], args: argparse.Namespace, device: torch.device) -> str:
    inputs = prepare_inputs(processor, messages, device)
    input_len = inputs["input_ids"].shape[-1]
    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
        "temperature": args.temperature if args.temperature > 0 else None,
        "top_p": args.top_p if args.temperature > 0 else None,
    }
    generation_kwargs = {k: v for k, v in generation_kwargs.items() if v is not None}
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generation_kwargs)
    new_ids = output_ids[:, input_len:]
    tokenizer = getattr(processor, "tokenizer", processor)
    return tokenizer.batch_decode(new_ids, skip_special_tokens=True)[0].strip()


def extract_answer(text: str) -> str:
    matches = re.findall(r"<answer>(.*?)</answer>", text, flags=re.DOTALL)
    return matches[-1].strip() if matches else text.strip()


def extract_tool_call(text: str) -> dict[str, Any] | None:
    matches = re.findall(r"<tool_call>(.*?)</tool_call>", text, flags=re.DOTALL)
    if not matches:
        return None
    payload = matches[-1].strip()
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        # Some base models emit Python-style dicts. Keep this fallback local and strict.
        import ast

        parsed = ast.literal_eval(payload)
        if not isinstance(parsed, dict):
            raise ValueError(f"tool call is not a dict: {payload}")
        return parsed


def round_by_factor(number: int, factor: int) -> int:
    return round(number / factor) * factor


def ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(height: int, width: int, factor: int = IMAGE_FACTOR) -> tuple[int, int]:
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > MAX_PIXELS:
        beta = math.sqrt((height * width) / MAX_PIXELS)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def crop_from_tool_call(image: Image.Image, tool_call: dict[str, Any]) -> tuple[Image.Image, list[int]]:
    if tool_call.get("name") != "image_zoom_in_tool":
        raise ValueError(f"unsupported tool: {tool_call.get('name')}")
    args = tool_call.get("arguments") or {}
    bbox = args.get("bbox_2d") or args.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError(f"invalid bbox in tool call: {tool_call}")

    width, height = image.size
    left, top, right, bottom = [int(round(float(x))) for x in bbox]
    left = max(0, min(width, left))
    right = max(0, min(width, right))
    top = max(0, min(height, top))
    bottom = max(0, min(height, bottom))
    if right <= left or bottom <= top:
        raise ValueError(f"empty bbox after clipping: {[left, top, right, bottom]}")

    cropped = image.crop((left, top, right, bottom))
    new_h, new_w = smart_resize(cropped.height, cropped.width)
    cropped = cropped.resize((new_w, new_h), resample=Image.BICUBIC)
    return cropped, [left, top, right, bottom]


def run_sample(model, processor, row: dict[str, Any], args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    original_image = extract_first_image(row)
    messages = build_initial_messages(row, original_image)
    turns = []
    final_text = ""
    status = "success"

    for turn_idx in range(max(1, args.max_turns)):
        response = generate_once(model, processor, messages, args, device)
        final_text = response
        turn_info: dict[str, Any] = {"turn": turn_idx, "assistant": response}

        if args.no_agent_tools or "<answer>" in response:
            turns.append(turn_info)
            break

        tool_call = extract_tool_call(response)
        if not tool_call:
            turns.append(turn_info)
            break

        try:
            cropped, bbox = crop_from_tool_call(original_image, tool_call)
            turn_info["tool_call"] = tool_call
            turn_info["bbox_used"] = bbox
            messages.extend(
                [
                    {"role": "assistant", "content": response},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "<tool_response>"},
                            {"type": "image", "image": cropped},
                            {"type": "text", "text": USER_PROMPT},
                            {"type": "text", "text": "</tool_response>"},
                        ],
                    },
                ]
            )
            turns.append(turn_info)
        except Exception as exc:
            turn_info["tool_error"] = str(exc)
            turns.append(turn_info)
            status = "tool_error"
            break
    else:
        status = "max_turns"

    extra = row.get("extra_info") or {}
    reward_model = row.get("reward_model") or {}
    return {
        "data_source": row.get("data_source"),
        "env_name": row.get("env_name"),
        "index": extra.get("index"),
        "split": extra.get("split"),
        "question": extra.get("question"),
        "ground_truth": reward_model.get("ground_truth"),
        "answer": extra.get("answer"),
        "prediction": extract_answer(final_text),
        "raw_prediction": final_text,
        "status": status,
        "turns": turns,
    }


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)

    data_files = iter_data_files(args)
    missing = [str(path) for path in data_files if not path.is_file()]
    if missing:
        print(f"Missing data files: {missing}", file=sys.stderr)
        return 2
    if not data_files:
        print(f"No parquet files found under {args.data_dir}", file=sys.stderr)
        return 2

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    print(f"repo_root={REPO_ROOT}")
    print(f"model_path={args.model_path}")
    print(f"device={device} dtype={dtype}")
    print(f"data_files={[str(path) for path in data_files]}")
    print(f"output={args.output}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model, processor = load_model(args.model_path, device, dtype, args.trust_remote_code)

    processed = 0
    failed = 0
    started = time.time()
    with args.output.open("w", encoding="utf-8") as f:
        iterator = iter_rows(data_files, args)
        total = None if args.limit < 0 else args.limit
        for data_file, row_idx, row in tqdm(iterator, total=total, desc="infer"):
            record = {
                "source_file": str(data_file),
                "row_number": row_idx,
            }
            try:
                record.update(run_sample(model, processor, row, args, device))
            except Exception as exc:
                failed += 1
                record.update(
                    {
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    }
                )
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            processed += 1

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    elapsed = time.time() - started
    print(f"done processed={processed} failed={failed} elapsed_sec={elapsed:.1f}")
    print(f"saved={args.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
