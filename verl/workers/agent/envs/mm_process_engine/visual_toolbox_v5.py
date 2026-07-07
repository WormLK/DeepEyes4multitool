import numpy as np
import copy
from verl.workers.agent.tool_envs import ToolBase
from typing import Optional, List, Dict, Any
from PIL import Image
import re
import json
from verl.workers.agent.envs.mm_process_engine.prompt import PROMPT
from math import ceil, floor
# 临时修复
# ToolBase.registry = {}

class VisualToolBoxV5(ToolBase):
    name = "visual_toolbox_v5"
    # user_prompt = "Here is the cropped image returned after you calling the function {}.\nIf the images provided above are sufficient to answer the user's question, please put your final answer within <answer></answer>. Otherwise you can continue to call tools within <tool_call></tool_call>."
    user_prompt = PROMPT.TURN_PROMPT_V5
    max_action_per_turn = 3
    max_resize_pixels = 4096 * 4096

    def __init__(self, _name, _desc, _params, **kwargs):
        super().__init__(
            name=self.name,
        )
        self.chatml_history = []
        self.multi_modal_data = None
        self.original_image = None
        self.current_image = None
        self.history = []


    def extract_answer(self, action_string: str) -> Dict[str, any]:
        answer = re.findall(r'<answer>(.*?)</answer>', action_string, re.DOTALL)
        return answer[-1] if answer else None
        
    def extract_action(self, action_string: str) -> Dict[str, Any]:
        tool_calls = re.findall(r'<tool_call>(.*?)</tool_call>', action_string, re.DOTALL)
        return [{"tool_call": call.strip()} for call in tool_calls] if tool_calls else []

    def execute(self, action_string: str, **kwargs) -> tuple:
        """
        Execute the tool functionality based on the action string.
        
        Args:
            action_string: The string containing the tool call in XML tags.
            
        Returns:
            observation: The structured observation with the processed image.
            reward: 0.1 if tool call is successful with correct JSON format, 0 otherwise.
            done: Whether the episode is terminated.
            info: Additional info.
        """
        
        answer = self.extract_answer(action_string)
        if answer:
            return "", 0.0, True, {}
        action = self.extract_action(action_string)
        if not action:
            return "", 0.0, True, {}
        # try:
        #     tool_call = json.loads(action.strip())  # 或使用 literal_eval
        # except Exception as e:
        #     error_msg = f"Invalid tool call format: {action.strip()}. Error: {e}"
        #     obs = "<|im_end|>\n<|im_start|>user\n" + f"Error: {str(error_msg)}" + "<|im_end|>\n<|im_start|>assistant\n"
        #     info = {"error": str(e), "status": "failed"}
        #     return obs, 0.0, False, {}
        if len(action) > self.max_action_per_turn:
            action = action[:self.max_action_per_turn]
        response_images = []
        tool_names = []
        tool_call_str = "\n"
        try:
            for act in action:
                tool_call_str += act['tool_call'] 
                tool_call_str += "\n"
                tool_call = json.loads(act['tool_call'])
                tool_name = tool_call["name"]
                args = tool_call["arguments"]

                processed_image, op_info = self.apply_tool(tool_name, args)
                self.current_image = processed_image
                self.update_current_size()
                self.history.append(op_info)
                tool_names.append(tool_name)
                response_images.append(processed_image)
            # Prepare the observation
            tool_response = "<tool_response>" +"\n" +  "<image>" + "\n" + "</tool_response>" + "\n"
            tool_response = tool_response * len(response_images)
            # obs = {
            #     "prompt": "<|im_end|>\n<|im_start|>user\n" + "<tool_response>" + image_token + "</tool_response>" + self.user_prompt.format(tool_call_str) + "<|im_end|>\n<|im_start|>assistant\n",
            #     "multi_modal_data": {"image": current_image}
            # }
            obs = {
                "prompt": "<|im_end|>\n<|im_start|>user\n" + tool_response + self.user_prompt+ "<|im_end|>\n<|im_start|>assistant\n",
                "multi_modal_data": {"image": response_images}
            }
            reward = 0.0  # Reward for successful tool call with correct JSON
            done = False
            info = {"status": "success", "tool_used": tool_names[-1], "tool_history": self.history.copy()}
            print(f'[DEBUG] SUCCESS ACTION {action_string=}')
            return obs, reward, done, info
        except Exception as e:
            # Return an error observation if something goes wrong
            print(f'[DEBUG] Execute WRONG - {str(e)} {action_string=}')
            obs = "<|im_end|>\n<|im_start|>user\n" + f"Error: {str(e)}" + "<|im_end|>\n<|im_start|>assistant\n"
            reward = 0.0  # No reward for failed execution
            done = False
            info = {"error": str(e), "status": "failed"}
            return obs, reward, done, info

    def reset(self, raw_prompt, multi_modal_data, origin_multi_modal_data, **kwargs):
        self.chatml_history = raw_prompt
        self.multi_modal_data = origin_multi_modal_data
        assert 'image' in self.multi_modal_data.keys(), f'[ERROR] {origin_multi_modal_data=}'
        assert len(self.multi_modal_data['image']) > 0, f'[ERROR] {self.multi_modal_data["image"]=}'

        self.original_image = self.multi_modal_data['image'][0]
        self.current_image = self.original_image
        self.history = []
        self.update_current_size()

    def update_current_size(self):
        self.height = self.current_image.height
        self.width = self.current_image.width

    def apply_tool(self, tool_name, args):
        if tool_name == "image_zoom_in_tool":
            bbox = args.get("bbox_2d", args.get("bbox"))
            if not bbox or len(bbox) != 4:
                raise ValueError("ZOOM IN ARGUMENTS ARE INVALID")
            bbox = self.maybe_resize_bbox(*bbox)
            if not bbox:
                raise ValueError("ZOOM IN ARGUMENTS ARE INVALID")
            image = self.current_image.crop(bbox)
            return image, {"tool": tool_name, "bbox_2d": bbox, "size": image.size}

        if tool_name == "image_rotate_tool":
            angle = args.get("angle")
            if not isinstance(angle, (int, float)):
                raise ValueError("ROTATE ARGUMENTS ARE INVALID")
            expand = bool(args.get("expand", True))
            image = self.current_image.rotate(angle, expand=expand)
            return image, {"tool": tool_name, "angle": angle, "expand": expand, "size": image.size}

        if tool_name == "image_flip_tool":
            direction = args.get("direction", args.get("mode", "horizontal"))
            if direction in ("horizontal", "left_right", "lr"):
                image = self.current_image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            elif direction in ("vertical", "top_bottom", "tb"):
                image = self.current_image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            else:
                raise ValueError("FLIP ARGUMENTS ARE INVALID")
            return image, {"tool": tool_name, "direction": direction, "size": image.size}

        if tool_name == "image_resize_tool":
            image, resize_info = self.resize_current_image(args)
            resize_info["tool"] = tool_name
            return image, resize_info

        if tool_name == "image_reset_tool":
            image = self.original_image
            return image, {"tool": tool_name, "size": image.size}

        raise ValueError(f"Unknown tool name: {tool_name}")

    def resize_current_image(self, args):
        scale = args.get("scale")
        width = args.get("width")
        height = args.get("height")

        if scale is not None:
            if not isinstance(scale, (int, float)) or scale <= 0:
                raise ValueError("RESIZE ARGUMENTS ARE INVALID")
            width = int(round(self.width * scale))
            height = int(round(self.height * scale))
        elif width is not None and height is None:
            if not isinstance(width, int) or width <= 0:
                raise ValueError("RESIZE ARGUMENTS ARE INVALID")
            height = int(round(self.height * width / self.width))
        elif height is not None and width is None:
            if not isinstance(height, int) or height <= 0:
                raise ValueError("RESIZE ARGUMENTS ARE INVALID")
            width = int(round(self.width * height / self.height))

        if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            raise ValueError("RESIZE ARGUMENTS ARE INVALID")
        if width * height > self.max_resize_pixels:
            raise ValueError("RESIZE TARGET IS TOO LARGE")

        image = self.current_image.resize((width, height), Image.Resampling.LANCZOS)
        return image, {"width": width, "height": height, "size": image.size}

    def validate_bbox(self, left, top, right, bottom):
        try:
            assert left < right and bottom > top, f'invalid shape for {left=}, {top=}, {right=}, {bottom=}'
            height = bottom - top
            width = right - left
            assert max(height, width) / min(height, width) <= 100, f"aspect ratio error: {left=}, {top=}, {right=}, {bottom=}"
            return True
        except Exception as err:
            print(f' [ERROR vl_agent #2] {err=}')
            return False


    def maybe_resize_bbox(self, left, top, right, bottom):
        left = max(0, left)
        top = max(0, top)
        right = min(self.width, right)
        bottom = min(self.height, bottom)
        if not self.validate_bbox(left, top, right, bottom):
            return None

        height = bottom - top
        width = right - left
        if height < 28 or width < 28:
            center_x = (left + right) / 2.0
            center_y = (top + bottom) / 2.0
            ratio = 28 / min(height, width)
            new_half_height = ceil(height * ratio * 0.5)
            new_half_width = ceil(width * ratio * 0.5)
            new_left = floor(center_x - new_half_width)
            new_right = ceil(center_x + new_half_width)
            new_top = floor(center_y - new_half_height)
            new_bottom = ceil(center_y + new_half_height)
            if not self.validate_bbox(new_left, new_top, new_right, new_bottom):
                return None
            return [new_left, new_top, new_right, new_bottom]
        return [left, top, right, bottom]
    
if __name__ == "__main__":
    # Example usage (for testing)
    tool = VisualToolBox("visual_toolbox", "Tool for image processing", {})
    
    # Test zoom in tool (should return reward=0.1)
    zoom_in_action = """
    <tool_call>
    {"name": "image_zoom_in_tool", "arguments": {"image_path": "test.jpg", "bbox": [10, 10, 100, 100]}}
    </tool_call>
    """
    obs, reward, done, info = tool.execute(zoom_in_action)
    print(f"Zoom in result - Reward: {reward}, Info: {info}")
    
    # Test rotate tool (should return reward=0.1)
    rotate_action = """
    <tool_call>
    {"name": "image_rotate_tool", "arguments": {"image_path": "test.jpg", "angle": 90}}
    </tool_call>
    """
    obs, reward, done, info = tool.execute(rotate_action)
    print(f"Rotate result - Reward: {reward}, Info: {info}")
    
    # Test invalid JSON (should return reward=0.0)
    invalid_action = """
    <tool_call>
    {"name": "image_rotate_tool", "arguments": {"image_path": "test.jpg", "angle": 90}
    </tool_call>
    """
    obs, reward, done, info = tool.execute(invalid_action)
    print(f"Invalid JSON result - Reward: {reward}, Info: {info}")
    
    # Test unknown tool (should return reward=0.0)
    unknown_tool_action = """
    <tool_call>
    {"name": "unknown_tool", "arguments": {"param": "value"}}
    </tool_call>
    """
    obs, reward, done, info = tool.execute(unknown_tool_action)
    print(f"Unknown tool result - Reward: {reward}, Info: {info}")
