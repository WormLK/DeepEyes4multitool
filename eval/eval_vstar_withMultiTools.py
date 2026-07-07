import os
import json
import numpy as np
import multiprocessing
multiprocessing.set_start_method('spawn', force=True)
import argparse
import torch
from tqdm import tqdm
import math
from io import BytesIO
from PIL import Image
import base64
import io
from openai import OpenAI
import requests
import ast


parser = argparse.ArgumentParser()
parser.add_argument('--model_name', type=str, default='qwen', help='Model name for result save')
parser.add_argument('--api_key', type=str, default='EMPTY', help='API key')
parser.add_argument('--api_url', type=str, default='http://10.39.19.140:8000/v1', help='API URL')
parser.add_argument('--vstar_bench_path', type=str, default=None, help='Path to the V* benchmark')
parser.add_argument('--save_path', type=str, default=None, help='Path to save the results')
parser.add_argument('--eval_model_name', type=str, default=None, help='Model name for evaluation')
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--max_turns', type=int, default=10, help='Maximum assistant turns per sample')
parser.add_argument('--temperature', type=float, default=0.0, help='Sampling temperature for the VLLM server')
parser.add_argument(
    '--save_crop_dir',
    type=str,
    default=None,
    help='Directory to save cropped tool-response images. Default: SAVE_PATH/MODEL_NAME/crops',
)
args = parser.parse_args()


openai_api_key = args.api_key
openai_api_base = args.api_url

client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)
if args.eval_model_name is None:
    response = requests.get(f"{openai_api_base}/models")
    models = response.json()
    eval_model_name = models['data'][0]['id']
else:
    eval_model_name = args.eval_model_name

vstar_bench_path = args.vstar_bench_path
save_path = args.save_path
save_path = os.path.join(save_path, args.model_name)
os.makedirs(save_path, exist_ok=True)
crop_save_root = args.save_crop_dir or os.path.join(save_path, "crops")
os.makedirs(crop_save_root, exist_ok=True)
abc_map = {1: 'A', 2: 'B', 3: 'C', 4: 'D', 5: 'E', 6: 'F'}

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
- For small objects, fine-grained attributes, colors, text, counting, or relative-position questions, prefer image_zoom_in_tool first.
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
Do not output only <think>. Do not output <tool_call> and <answer> in the same assistant message. If you call a tool, wait for the tool response before answering.

Examples:
<tool_call>
{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [10, 20, 100, 200], "label": "the apple on the desk"}}  
</tool_call>
<tool_call>
{"name": "image_rotate_tool", "arguments": {"angle": 90, "expand": true}}
</tool_call>
<tool_call>
{"name": "image_resize_tool", "arguments": {"scale": 2.0}}
</tool_call>"""
USER_PROMPT_V2 = "\nThink first. For small objects, colors, attributes, text, counting, or relative positions, prefer calling image_zoom_in_tool before answering. If you call image_zoom_in_tool, you must provide bbox_2d as [x1, y1, x2, y2] with four numeric pixel coordinates; never call it with only a label. If visual processing is needed, call at most one image tool and wait for the tool response. If no more tools are needed, answer. Format strictly as either: <think>...</think> <tool_call>...</tool_call> OR <think>...</think> <answer>...</answer>. Do not output only <think>. Do not output <tool_call> and <answer> in the same turn. "

instruction_prompt_before = """Question: {question}
Options: {options}
""" + USER_PROMPT_V2

user_prompt = USER_PROMPT_V2

start_token = "<tool_call>"
end_token = "</tool_call>"
FORMAT_REPAIR_PROMPT = (
    "Your previous response did not contain a valid <tool_call> or <answer>. "
    "Please respond again using exactly one of these formats: "
    "<think>...</think> <tool_call>{\"name\": \"image_zoom_in_tool\", \"arguments\": {\"bbox_2d\": [x1, y1, x2, y2]}}</tool_call> "
    "OR <think>...</think> <answer>...</answer>. Do not output only <think>."
)

def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def encode_pil_image_to_base64(pil_image):
    buffered = BytesIO()
    pil_image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
    return img_str


def extract_answer_text(text):
    if not text:
        return None
    if '</answer>' in text and '<answer>' in text:
        return text.split('<answer>')[1].split('</answer>')[0].strip()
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

# the following code is copied from qwen-vl-utils
def round_by_factor(number: int, factor: int) -> int:
    """Returns the closest integer to 'number' that is divisible by 'factor'."""
    return round(number / factor) * factor

def ceil_by_factor(number: int, factor: int) -> int:
    """Returns the smallest integer greater than or equal to 'number' that is divisible by 'factor'."""
    return math.ceil(number / factor) * factor

def floor_by_factor(number: int, factor: int) -> int:
    """Returns the largest integer less than or equal to 'number' that is divisible by 'factor'."""
    return math.floor(number / factor) * factor

def smart_resize(
    height: int, width: int, factor: int = IMAGE_FACTOR, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS
) -> tuple[int, int]:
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


def resize_with_limit(image, args):
    scale = args.get("scale")
    width = args.get("width")
    height = args.get("height")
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


def apply_tool(tool_name, args, current_image, original_image):
    if args is None:
        args = {}

    if tool_name == "image_zoom_in_tool":
        bbox = args.get("bbox_2d") or args.get("bbox")
        bbox = normalize_bbox(bbox, current_image)
        left, top, right, bottom = bbox
        processed_image = current_image.crop((left, top, right, bottom))
        new_w, new_h = smart_resize((right - left), (bottom - top), factor=IMAGE_FACTOR)
        processed_image = processed_image.resize((new_w, new_h), resample=Image.BICUBIC)
        return processed_image, {
            "tool": tool_name,
            "bbox_2d": bbox,
            "input_size": list(current_image.size),
            "output_size": list(processed_image.size),
        }

    if tool_name == "image_rotate_tool":
        angle = args.get("angle")
        if not isinstance(angle, (int, float)):
            raise ValueError(f"invalid rotate angle: {angle}")
        expand = bool(args.get("expand", True))
        processed_image = current_image.rotate(angle, expand=expand)
        return processed_image, {
            "tool": tool_name,
            "angle": angle,
            "expand": expand,
            "input_size": list(current_image.size),
            "output_size": list(processed_image.size),
        }

    if tool_name == "image_flip_tool":
        direction = args.get("direction", args.get("mode", "horizontal"))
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
        processed_image, resize_info = resize_with_limit(current_image, args)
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
        return tool_name[len("image_"):-len("_tool")]
    return tool_name


def process(img_arg):
    img, test_path = img_arg
    img_path = os.path.join(test_path, img)
    anno_path = os.path.join(test_path, img.replace('.jpg', '.json'))
    with open(anno_path, 'r') as f:
        anno = json.load(f)
    question = anno['question']
    options = anno['options']

    option_str = "\n"
    for i in range(len(options)):
        option_str += abc_map[i + 1] + '. ' + options[i] + '\n'
    
    prompt = instruction_prompt_before.format(question=question, options=option_str)
    pil_img = Image.open(img_path).convert("RGB")
    current_image = pil_img

    base64_image = encode_image_to_base64(img_path)

    messages = [
        {
            "role": "system",
            "content": instruction_prompt_system,
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    print_messages = [
        {
            "role": "system",
            "content": instruction_prompt_system,
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"}},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    chat_message = messages

    response_message = ""

    status = 'success'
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
                    action_list = extract_tool_call(response_message)
                except Exception as e:
                    status = "malformed_tool_call"
                    print(f"Malformed tool call in {img}: {e}")
                    print_messages.append(
                        {
                            "role": "assistant",
                            "content": response_message,
                        }
                    )
                    break

                bbox_list = []
                cropped_pil_image_content_list = []

                tool_name = action_list.get("name")
                tool_args = action_list.get("arguments") or {}
                try:
                    tool_image, op_info = apply_tool(tool_name, tool_args, current_image, pil_img)
                except Exception as e:
                    status = "invalid_tool_call"
                    print(f"Invalid tool call in {img}: {e}; raw={response_message[:300]!r}")
                    print_messages.append(
                        {
                            "role": "assistant",
                            "content": response_message,
                        }
                    )
                    break
                current_image = tool_image
                test_type = os.path.basename(test_path)
                crop_dir = os.path.join(crop_save_root, test_type)
                os.makedirs(crop_dir, exist_ok=True)
                crop_name = f"{os.path.splitext(img)[0]}_turn{turn_idx}_{tool_type_from_name(tool_name)}0.jpg"
                crop_path = os.path.join(crop_dir, crop_name)
                tool_image.convert("RGB").save(crop_path, quality=95)
                tool_outputs.append(
                    {
                        "turn": turn_idx,
                        "tool": tool_name,
                        "args": tool_args,
                        "op_info": op_info,
                        "image_path": crop_path,
                        "crop_path": crop_path,
                        "source_image": img,
                        "image_size": list(tool_image.size),
                        "crop_size": list(tool_image.size),
                    }
                )
                cropped_pil_image = encode_pil_image_to_base64(tool_image)
                bbox_list.append(op_info.get("bbox_2d"))
                cropped_pil_image_content = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{cropped_pil_image}"}}
                cropped_pil_image_content_list.append(cropped_pil_image_content)

                if len(bbox_list) == 1:
                    bbox_list = bbox_list[0]
                user_msg = user_prompt

                content_f = []
                content_f.append({"type": "text", "text": "<tool_response>"})
                for cropped_pil_image_content in cropped_pil_image_content_list:
                    content_f.append(cropped_pil_image_content)
                content_f.append({"type": "text", "text": user_msg})
                content_f.append({"type": "text", "text": "</tool_response>"})

                _message =[
                    {
                        "role": "assistant",
                        "content": response_message,
                    },
                    {
                        "role": "user",
                        "content": content_f,
                    }
                ]

                chat_message.extend(_message)
            
                p_message =[
                    {
                        "role": "assistant",
                        "content": response_message,
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,"}},
                            {"type": "text", "text": user_msg},
                        ],
                    }
                ]
                print_messages.extend(p_message)
                turn_idx += 1
                try_count += 1
                response_message = ""
                continue
            answer_text = extract_answer_text(response_message)
            if answer_text is not None:
                output_text = answer_text
                p_message =[
                    {
                        "role": "assistant",
                        "content": response_message,
                    }
                ]
                print_messages.extend(p_message)
                break
            else:
                p_message =[
                    {
                        "role": "assistant",
                        "content": response_message,
                    }
                ]
                print_messages.extend(p_message)

                repair_message = {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": FORMAT_REPAIR_PROMPT},
                    ],
                }
                chat_message.extend(
                    [
                        {
                            "role": "assistant",
                            "content": response_message,
                        },
                        repair_message,
                    ]
                )
                print_messages.append(repair_message)
            try_count += 1
        else:
            status = "max_turns"
    except Exception as e:
        print(f"Error!!!!", e)
        status = 'error'
                

    if not output_text:
        answer_text = extract_answer_text(response_message)
        output_text = answer_text if answer_text is not None else response_message

    if status == 'success' and extract_answer_text(response_message) is None:
        status = 'format_error'

    if not output_text:
        output_text = response_message

    save_info = {}
    save_info['image'] = img
    save_info['question'] = question
    save_info['answer'] = anno['options'][0]
    save_info['pred_ans'] = output_text
    save_info['tool_outputs'] = tool_outputs
    save_info['context_images'] = [
        {
            "type": tool_type_from_name(item["tool"]),
            "path": item["image_path"],
            "tool": item["tool"],
            "args": item["args"],
            "op_info": item["op_info"],
            "turn": item["turn"],
            "source_image": item["source_image"],
            "size": item["image_size"],
        }
        for item in tool_outputs
    ]
    save_info['pred_output'] = print_messages
    save_info['status'] = status
    return save_info


if __name__ == "__main__":
    test_types = ['direct_attributes', 'relative_position']

    for test_type in test_types:
        save_name = f"result_{test_type}_{args.model_name}.jsonl"
        save_json = []
        test_path = os.path.join(vstar_bench_path, test_type)
        pool = multiprocessing.Pool(processes=args.num_workers)
        image_files = list(filter(lambda file: '.json' not in file, os.listdir(test_path)))
        image_args = [[img, test_path] for img in image_files]

        with tqdm(total=len(image_args), desc="Processing V* "+test_type) as pbar:
            for result in pool.imap(process, image_args):
                if result is not None:
                    save_json.append(result)
                    pbar.update(1)

        pool.close()
        pool.join()
    
        with open(os.path.join(save_path, save_name), 'w') as f:
            for item in save_json:
                f.write(json.dumps(item) + '\n')
