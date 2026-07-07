import argparse
import ast
import base64
import json
import math
import multiprocessing
import os
from io import BytesIO

import pandas as pd
import requests
from openai import OpenAI
from PIL import Image
from tqdm import tqdm


multiprocessing.set_start_method("spawn", force=True)


parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str, default="qwen", help="Model name for result save")
parser.add_argument("--api_key", type=str, default="EMPTY", help="API key")
parser.add_argument("--api_url", type=str, default="http://127.0.0.1:8000/v1", help="OpenAI-compatible API URL")
parser.add_argument(
    "--dataset_path",
    type=str,
    default="/data00/users/wanglikun/ProjWormLK/DeepEyes/datasets/DeepEyes-Datasets-47k",
    help="Path to DeepEyes-Datasets-47k directory or parquet file",
)
parser.add_argument("--save_path", type=str, required=True, help="Root path to save results")
parser.add_argument("--eval_model_name", type=str, default=None, help="Model id served by vLLM")
parser.add_argument("--num_workers", type=int, default=8)
parser.add_argument("--max_turns", type=int, default=10, help="Maximum assistant turns per sample")
parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
parser.add_argument("--start", type=int, default=0, help="Start row index")
parser.add_argument("--limit", type=int, default=None, help="Maximum number of rows to run")
parser.add_argument(
    "--save_crop_dir",
    type=str,
    default=None,
    help="Directory to save tool-response images. Default: SAVE_PATH/MODEL_NAME/tool_images",
)
parser.add_argument(
    "--output_name",
    type=str,
    default=None,
    help="Output jsonl file name. Default: result_deepeyes47k_MODEL_NAME.jsonl",
)
parser.add_argument(
    "--parse_only",
    action="store_true",
    help="Only parse DeepEyes-47k samples and write metadata without calling the model API.",
)
args = parser.parse_args()


openai_api_key = args.api_key
openai_api_base = args.api_url
client = OpenAI(api_key=openai_api_key, base_url=openai_api_base)
DATAFRAME = None

if args.eval_model_name is None:
    if args.parse_only:
        eval_model_name = "parse_only"
    else:
        response = requests.get(f"{openai_api_base}/models")
        models = response.json()
        eval_model_name = models["data"][0]["id"]
else:
    eval_model_name = args.eval_model_name

save_path = os.path.join(args.save_path, args.model_name)
os.makedirs(save_path, exist_ok=True)
tool_image_root = args.save_crop_dir or os.path.join(save_path, "tool_images")
os.makedirs(tool_image_root, exist_ok=True)

IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28

instruction_prompt_system = """You are a helpful assistant.

# Tools
You may call image-processing tools to inspect or transform the current image before answering.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type":"function","function":{"name":"image_zoom_in_tool","description":"Crop and zoom in on a specific region of the current image using a bounding box. Use this when a small object, attribute, text, or local relation is hard to see.","parameters":{"type":"object","properties":{"bbox_2d":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,"description":"The bounding box [x1, y1, x2, y2] in pixel coordinates of the current image. (x1, y1) is top-left and (x2, y2) is bottom-right."},"label":{"type":"string","description":"Optional short label for the target region or object."}},"required":["bbox_2d"]}}}
{"type":"function","function":{"name":"image_rotate_tool","description":"Rotate the current image by a specified angle. Use this when the image or relevant object is tilted or upside down.","parameters":{"type":"object","properties":{"angle":{"type":"number","description":"Rotation angle in degrees. Positive values rotate counterclockwise."},"expand":{"type":"boolean","description":"Whether to expand the canvas to fit the full rotated image. Default is true."}},"required":["angle"]}}}
{"type":"function","function":{"name":"image_flip_tool","description":"Flip the current image horizontally or vertically. Use this only when a mirrored or inverted view is helpful for understanding orientation or layout.","parameters":{"type":"object","properties":{"direction":{"type":"string","enum":["horizontal","vertical","left_right","top_bottom","lr","tb"],"description":"Flip direction. horizontal/left_right/lr flips left-right; vertical/top_bottom/tb flips top-bottom."}},"required":["direction"]}}}
{"type":"function","function":{"name":"image_resize_tool","description":"Resize the current image by scale or target dimensions. Use this to enlarge or shrink the full current image while preserving the visible content.","parameters":{"type":"object","properties":{"scale":{"type":"number","description":"Resize scale factor, e.g. 2.0 to enlarge or 0.5 to shrink."},"width":{"type":"integer","description":"Target width in pixels. If height is omitted, aspect ratio is preserved."},"height":{"type":"integer","description":"Target height in pixels. If width is omitted, aspect ratio is preserved."}},"required":[]}}}
{"type":"function","function":{"name":"image_reset_tool","description":"Reset the current image back to the original image. Use this before inspecting a different region after prior transformations.","parameters":{"type":"object","properties":{},"required":[]}}}
</tools>

# How to call a tool
Return exactly one JSON object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

Tool-use policy:
- For small objects, fine-grained attributes, colors, text, counting, charts, documents, or relative-position questions, prefer image_zoom_in_tool first.
- If you call image_zoom_in_tool, arguments must include bbox_2d with exactly four numeric pixel coordinates. Do not call it with only a label.
- If you cannot estimate a valid bbox_2d, do not call image_zoom_in_tool; answer directly or use another valid tool only if it is truly useful.
- Use image_resize_tool only when the whole current image is too small or too large.
- Use image_rotate_tool only when the image or target object is visibly rotated or upside down.
- Use image_flip_tool only when a mirrored or inverted view is explicitly useful.
- Use image_reset_tool before inspecting a different region of the original image after prior transformations.

Call at most one tool per turn. The tool result will be returned as a new image in the next user message. You may then call another tool or provide the final answer.
Every assistant response must end with exactly one of:
1. <tool_call>...</tool_call>
2. <answer>...</answer>
Do not output only <think>. Do not output <tool_call> and <answer> in the same assistant message. If you call a tool, wait for the tool response before answering."""

USER_PROMPT_V2 = (
    "\nThink first. For small objects, colors, attributes, text, counting, charts, documents, "
    "or relative positions, prefer calling image_zoom_in_tool before answering. "
    "If visual processing is needed, call at most one image tool and wait for the tool response. "
    "If no more tools are needed, answer. Format strictly as either: "
    "<think>...</think> <tool_call>...</tool_call> OR <think>...</think> <answer>...</answer>. "
    "Do not output only <think>. Do not output <tool_call> and <answer> in the same turn. "
)

start_token = "<tool_call>"
end_token = "</tool_call>"
FORMAT_REPAIR_PROMPT = (
    "Your previous response did not contain a valid <tool_call> or <answer>. "
    "Please respond again using exactly one of these formats: "
    "<think>...</think> <tool_call>{\"name\": \"image_zoom_in_tool\", \"arguments\": {\"bbox_2d\": [x1, y1, x2, y2]}}</tool_call> "
    "OR <think>...</think> <answer>...</answer>. Do not output only <think>."
)


def resolve_dataset_file(dataset_path):
    if os.path.isfile(dataset_path):
        return dataset_path
    parquet_files = [
        os.path.join(dataset_path, name)
        for name in os.listdir(dataset_path)
        if name.endswith(".parquet")
    ]
    if not parquet_files:
        raise FileNotFoundError(f"No parquet file found under {dataset_path}")
    if len(parquet_files) > 1:
        parquet_files.sort()
    return parquet_files[0]


def init_worker(dataset_file):
    global DATAFRAME
    DATAFRAME = pd.read_parquet(dataset_file)


def safe_jsonable(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(k): safe_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_jsonable(v) for v in value]
    return value


def as_dict(value):
    value = safe_jsonable(value)
    return value if isinstance(value, dict) else {}


def as_list(value):
    value = safe_jsonable(value)
    return value if isinstance(value, list) else []


def encode_pil_image_to_base64(pil_image):
    buffered = BytesIO()
    pil_image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def extract_answer_text(text):
    if text and "</answer>" in text and "<answer>" in text:
        return text.split("<answer>")[1].split("</answer>")[0].strip()
    return None


def extract_tool_call(text):
    if start_token not in text or end_token not in text:
        return None
    action = text.split(start_token)[1].split(end_token)[0].strip()
    try:
        return json.loads(action)
    except json.JSONDecodeError:
        parsed = ast.literal_eval(action)
        if not isinstance(parsed, dict):
            raise ValueError(f"tool call is not a dict: {action}")
        return parsed


def round_by_factor(number, factor):
    return round(number / factor) * factor


def ceil_by_factor(number, factor):
    return math.ceil(number / factor) * factor


def floor_by_factor(number, factor):
    return math.floor(number / factor) * factor


def smart_resize(height, width, factor=IMAGE_FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def normalize_bbox(bbox, image):
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError(f"invalid bbox: {bbox}")
    width, height = image.size
    left, top, right, bottom = [int(round(float(x))) for x in bbox]
    left = max(0, min(width, left))
    right = max(0, min(width, right))
    top = max(0, min(height, top))
    bottom = max(0, min(height, bottom))
    if right <= left or bottom <= top:
        raise ValueError(f"empty bbox after clipping: {[left, top, right, bottom]}")
    return [left, top, right, bottom]


def resize_with_limit(image, tool_args):
    scale = tool_args.get("scale")
    width = tool_args.get("width")
    height = tool_args.get("height")
    cur_w, cur_h = image.size

    if scale is not None:
        if not isinstance(scale, (int, float)) or scale <= 0:
            raise ValueError(f"invalid resize scale: {scale}")
        width = int(round(cur_w * scale))
        height = int(round(cur_h * scale))
    elif width is not None and height is None:
        if not isinstance(width, int) or width <= 0:
            raise ValueError(f"invalid resize width: {width}")
        height = int(round(cur_h * width / cur_w))
    elif height is not None and width is None:
        if not isinstance(height, int) or height <= 0:
            raise ValueError(f"invalid resize height: {height}")
        width = int(round(cur_w * height / cur_h))
    elif width is None and height is None:
        raise ValueError("resize requires scale, width, or height")

    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise ValueError(f"invalid resize target: {(width, height)}")

    max_pixels = 4096 * 4096
    if width * height > max_pixels:
        ratio = math.sqrt(max_pixels / (width * height))
        width = max(1, int(width * ratio))
        height = max(1, int(height * ratio))

    resized = image.resize((width, height), resample=Image.BICUBIC)
    return resized, {"width": width, "height": height, "size": list(resized.size)}


def apply_tool(tool_name, tool_args, current_image, original_image):
    if tool_args is None:
        tool_args = {}

    if tool_name == "image_zoom_in_tool":
        bbox = tool_args.get("bbox_2d") or tool_args.get("bbox")
        bbox = normalize_bbox(bbox, current_image)
        left, top, right, bottom = bbox
        processed_image = current_image.crop((left, top, right, bottom))
        new_w, new_h = smart_resize(right - left, bottom - top, factor=IMAGE_FACTOR)
        processed_image = processed_image.resize((new_w, new_h), resample=Image.BICUBIC)
        return processed_image, {
            "tool": tool_name,
            "bbox_2d": bbox,
            "input_size": list(current_image.size),
            "output_size": list(processed_image.size),
        }

    if tool_name == "image_rotate_tool":
        angle = tool_args.get("angle")
        if not isinstance(angle, (int, float)):
            raise ValueError(f"invalid rotate angle: {angle}")
        expand = bool(tool_args.get("expand", True))
        processed_image = current_image.rotate(angle, expand=expand)
        return processed_image, {
            "tool": tool_name,
            "angle": angle,
            "expand": expand,
            "input_size": list(current_image.size),
            "output_size": list(processed_image.size),
        }

    if tool_name == "image_flip_tool":
        direction = tool_args.get("direction", tool_args.get("mode", "horizontal"))
        if direction in ("horizontal", "left_right", "lr"):
            processed_image = current_image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        elif direction in ("vertical", "top_bottom", "tb"):
            processed_image = current_image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        else:
            raise ValueError(f"invalid flip direction: {direction}")
        return processed_image, {
            "tool": tool_name,
            "direction": direction,
            "input_size": list(current_image.size),
            "output_size": list(processed_image.size),
        }

    if tool_name == "image_resize_tool":
        processed_image, resize_info = resize_with_limit(current_image, tool_args)
        resize_info.update({"tool": tool_name, "input_size": list(current_image.size)})
        return processed_image, resize_info

    if tool_name == "image_reset_tool":
        processed_image = original_image
        return processed_image, {
            "tool": tool_name,
            "input_size": list(current_image.size),
            "output_size": list(processed_image.size),
        }

    raise ValueError(f"unknown tool: {tool_name}")


def tool_type_from_name(tool_name):
    if tool_name.startswith("image_") and tool_name.endswith("_tool"):
        return tool_name[len("image_") : -len("_tool")]
    return tool_name


def get_first_image_bytes(images):
    images = as_list(images)
    if not images:
        raise ValueError("sample has no image")
    image_obj = images[0]
    if isinstance(image_obj, dict) and image_obj.get("bytes") is not None:
        return image_obj["bytes"]
    if isinstance(image_obj, (bytes, bytearray)):
        return bytes(image_obj)
    raise ValueError(f"unsupported image object: {type(image_obj)}")


def get_question(row):
    extra_info = as_dict(row.get("extra_info", {}))
    if extra_info.get("question"):
        return str(extra_info["question"])
    prompt = as_list(row.get("prompt", []))
    for message in prompt:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "user":
            content = str(message.get("content", ""))
            content = content.replace("<image>", "").strip()
            return content.split("Think first")[0].strip()
    return ""


def get_answer(row):
    reward_model = as_dict(row.get("reward_model", {}))
    extra_info = as_dict(row.get("extra_info", {}))
    return reward_model.get("ground_truth") or extra_info.get("answer") or ""


def sample_id_from_row(row, fallback_idx):
    extra_info = as_dict(row.get("extra_info", {}))
    index = extra_info.get("index", fallback_idx)
    data_source = row.get("data_source", "unknown")
    ability = row.get("ability", "unknown")
    return f"{data_source}_{ability}_{index}".replace("/", "_")


def process(row_idx):
    if DATAFRAME is None:
        raise RuntimeError("DATAFRAME is not initialized in worker")
    row = DATAFRAME.iloc[row_idx].to_dict()
    row = safe_jsonable(row)
    if not isinstance(row, dict):
        row = {}
    sample_id = sample_id_from_row(row, row_idx)
    question = ""
    answer = ""

    try:
        question = get_question(row)
        answer = get_answer(row)
        image_bytes = get_first_image_bytes(row.get("images"))
        pil_img = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        return {
            "sample_id": sample_id,
            "row_idx": row_idx,
            "data_source": row.get("data_source"),
            "ability": row.get("ability"),
            "env_name": row.get("env_name"),
            "question": question,
            "answer": answer,
            "reward_model": as_dict(row.get("reward_model", {})),
            "extra_info": as_dict(row.get("extra_info", {})),
            "pred_ans": "",
            "tool_outputs": [],
            "context_images": [],
            "pred_output": [],
            "status": "error",
            "error": f"sample_parse_error: {exc}",
        }

    if args.parse_only:
        return {
            "sample_id": sample_id,
            "row_idx": row_idx,
            "data_source": row.get("data_source"),
            "ability": row.get("ability"),
            "env_name": row.get("env_name"),
            "question": question,
            "answer": answer,
            "reward_model": as_dict(row.get("reward_model", {})),
            "extra_info": as_dict(row.get("extra_info", {})),
            "image_size": list(pil_img.size),
            "pred_ans": "",
            "tool_outputs": [],
            "context_images": [],
            "pred_output": [],
            "status": "parse_only",
        }

    current_image = pil_img
    base64_image = base64.b64encode(image_bytes).decode("utf-8")
    prompt = f"Question: {question}\n{USER_PROMPT_V2}"

    messages = [
        {"role": "system", "content": instruction_prompt_system},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    print_messages = [
        {"role": "system", "content": instruction_prompt_system},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"}},
                {"type": "text", "text": prompt},
            ],
        },
    ]

    chat_message = messages
    response_message = ""
    status = "success"
    try_count = 0
    turn_idx = 0
    tool_outputs = []
    output_text = ""

    try:
        while try_count < args.max_turns:
            if extract_answer_text(response_message) is not None:
                break

            params = {
                "model": eval_model_name,
                "messages": chat_message,
                "temperature": args.temperature,
                "max_tokens": 10240,
                "stop": ["<|im_end|>\n".strip()],
            }
            response = client.chat.completions.create(**params)
            response_message = response.choices[0].message.content or ""
            if not response_message:
                status = "empty_response"
                break

            if start_token in response_message and end_token in response_message:
                try:
                    action = extract_tool_call(response_message)
                except Exception as exc:
                    status = "malformed_tool_call"
                    print(f"Malformed tool call in {sample_id}: {exc}")
                    print_messages.append({"role": "assistant", "content": response_message})
                    break
                tool_name = action.get("name")
                tool_args = action.get("arguments") or {}
                try:
                    tool_image, op_info = apply_tool(tool_name, tool_args, current_image, pil_img)
                except Exception as exc:
                    status = "invalid_tool_call"
                    print(f"Invalid tool call in {sample_id}: {exc}; raw={response_message[:300]!r}")
                    print_messages.append({"role": "assistant", "content": response_message})
                    break
                current_image = tool_image

                subdir = os.path.join(
                    str(row.get("data_source", "unknown")),
                    str(row.get("ability", "unknown")),
                )
                image_dir = os.path.join(tool_image_root, subdir)
                os.makedirs(image_dir, exist_ok=True)
                image_name = f"{sample_id}_turn{turn_idx}_{tool_type_from_name(tool_name)}.jpg"
                image_path = os.path.join(image_dir, image_name)
                tool_image.convert("RGB").save(image_path, quality=95)

                tool_outputs.append(
                    {
                        "turn": turn_idx,
                        "tool": tool_name,
                        "args": tool_args,
                        "op_info": op_info,
                        "image_path": image_path,
                        "crop_path": image_path,
                        "source_sample": sample_id,
                        "image_size": list(tool_image.size),
                        "crop_size": list(tool_image.size),
                    }
                )

                tool_image_b64 = encode_pil_image_to_base64(tool_image)
                content_f = [
                    {"type": "text", "text": "<tool_response>"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{tool_image_b64}"}},
                    {"type": "text", "text": USER_PROMPT_V2},
                    {"type": "text", "text": "</tool_response>"},
                ]
                chat_message.extend(
                    [
                        {"role": "assistant", "content": response_message},
                        {"role": "user", "content": content_f},
                    ]
                )
                print_messages.extend(
                    [
                        {"role": "assistant", "content": response_message},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"}},
                                {"type": "text", "text": USER_PROMPT_V2},
                            ],
                        },
                    ]
                )
                turn_idx += 1
                try_count += 1
                response_message = ""
                continue

            answer_text = extract_answer_text(response_message)
            if answer_text is not None:
                output_text = answer_text
                print_messages.append({"role": "assistant", "content": response_message})
                break

            print_messages.append({"role": "assistant", "content": response_message})
            repair_message = {
                "role": "user",
                "content": [{"type": "text", "text": FORMAT_REPAIR_PROMPT}],
            }
            chat_message.extend(
                [
                    {"role": "assistant", "content": response_message},
                    repair_message,
                ]
            )
            print_messages.append(repair_message)
            try_count += 1
        else:
            status = "max_turns"
    except Exception as exc:
        print(f"Error on sample {sample_id}: {exc}")
        status = "error"

    if not output_text:
        answer_text = extract_answer_text(response_message)
        output_text = answer_text if answer_text is not None else response_message

    if status == "success" and extract_answer_text(response_message) is None:
        status = "format_error"

    if not output_text:
        output_text = response_message

    return {
        "sample_id": sample_id,
        "row_idx": row_idx,
        "data_source": row.get("data_source"),
        "ability": row.get("ability"),
        "env_name": row.get("env_name"),
        "question": question,
        "answer": answer,
        "reward_model": as_dict(row.get("reward_model", {})),
        "extra_info": as_dict(row.get("extra_info", {})),
        "pred_ans": output_text,
        "tool_outputs": tool_outputs,
        "context_images": [
            {
                "type": tool_type_from_name(item["tool"]),
                "path": item["image_path"],
                "tool": item["tool"],
                "args": item["args"],
                "op_info": item["op_info"],
                "turn": item["turn"],
                "source_sample": item["source_sample"],
                "size": item["image_size"],
            }
            for item in tool_outputs
        ],
        "pred_output": print_messages,
        "status": status,
    }


if __name__ == "__main__":
    dataset_file = resolve_dataset_file(args.dataset_path)
    df = pd.read_parquet(dataset_file)

    end = len(df) if args.limit is None else min(len(df), args.start + args.limit)
    records = list(range(args.start, end))
    total = len(records)

    output_name = args.output_name or f"result_deepeyes47k_{args.model_name}.jsonl"
    output_file = os.path.join(save_path, output_name)
    print(f"Dataset file: {dataset_file}")
    print(f"Rows: start={args.start}, end={end}, total={total}")
    print(f"Output file: {output_file}")
    if args.parse_only:
        print("Parse-only mode: model API will not be called.")

    with multiprocessing.Pool(
        processes=args.num_workers,
        initializer=init_worker,
        initargs=(dataset_file,),
    ) as pool, open(output_file, "w") as f:
        for result in tqdm(pool.imap(process, records), total=total, desc="Processing DeepEyes-47k"):
            if result is not None:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
