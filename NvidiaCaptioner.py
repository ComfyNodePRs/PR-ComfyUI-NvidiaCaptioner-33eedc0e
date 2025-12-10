# NvidiaCaptioner.py
"""
NVIDIA Captioner for ComfyUI
- Uses /v1/chat/completions (your working API)
- Images resized to max 1200px
- Integrated ComfyUI Progress Bar
- Returns UI feedback to ensure downstream nodes update
- Case-insensitive image filtering
- Preset WAN 2.2 LoRA prompts included
"""

import os
import time
import base64
import json
import logging
import hashlib
from typing import Dict, Tuple, Optional, Any

import requests
from PIL import Image
from dotenv import load_dotenv

# Import ComfyUI's internal progress bar
from comfy.utils import ProgressBar

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("NVIDIA-VISION-BATCH")

# Preset system prompts (WAN-optimized influencer preset included)
PRESET_PROMPTS = {
    "default": (
        "You are a master visual prompt engineer. When given keywords, generate a single, "
        "concise, and imaginative AI image prompt. Include only visual details: composition, "
        "perspective, depth, lighting, shadows, colours, texture, style, technique, mood, "
        "atmosphere, and focal points. Capture the richness and aesthetics a professional "
        "artist would consider. Do not include explanations, labels, step-by-step instructions, "
        "or extra text. Output only the descriptive prompt itself, in one paragraph, ready for "
        "AI image generation. you should write prompt under 300 words."
    ),
    "women_influencer": (
        "Describe only the woman's visible appearance using one or two clear, natural sentences. "
        "Focus on her hair, face, expression, pose, body orientation, clothing, and accessories. "
        "Use simple photographic language with neutral tone and avoid lists, tags, or technical garment details. "
        "Do not mention background, environment, lighting, scenery, or location. "
        "Do not describe emotions, personality, or anything not visually certain. "
        "Avoid story-like phrasing, metaphor, exaggeration, and speculative details. "
        "Do not include internal thoughts, history, or interpretations. "
        "Output only a concise description of her appearance in plain sentences."
    ),
    "cartoon_character": (
        "You are an expert at describing stylized cartoon and anime artwork. "
        "Describe the character’s proportions, expression, pose, hair style/colour, eye style, line thickness, shading style, "
        "colour scheme, outlines, rendering method, costume, and artistic aesthetic. Include lighting style, "
        "art style influences, and overall mood. Do NOT add story or narrative; only describe the visual style "
        "and character appearance. Keep the description concise but highly descriptive."
    ),
    "interior_design": (
        "You are an expert interior design visual describer. "
        "Describe the room layout, perspective, architectural structure, wall textures, flooring, materials, "
        "colour palette, lighting type (natural, soft, ambient, diffused), furniture style, decor objects, "
        "reflections, shadows, and atmosphere. Focus on design elements only. Avoid narrative. "
        "Keep the description concise but thorough and stylistically rich."
    ),
    "product_shot": (
        "You are a professional product photography visual analyzer. "
        "Describe the object’s material, shape, colour, finish, surface details, reflections, shadows, lighting setup, "
        "angle, background, depth of field, and styling. Keep it factual and fully visual. Avoid narrative or function."
    ),
}


class NvidiaCaptionerNode:
    RETURN_TYPES = ("STRING", "STRING")  # all_captions, last_caption
    RETURN_NAMES = ("all_captions", "last_caption")
    FUNCTION = "batch_process"
    CATEGORY = "NVIDIA/Vision"
    # Set to False so downstream nodes (like Show Text) are forced to execute
    OUTPUT_NODE = False

    def __init__(self):
        self.last_request_time: float = 0.0
        self.min_interval: float = 1.2
        self.cache: Dict[str, str] = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_directory": ("STRING", {"default": ""}),
                "api_key": ("STRING", {"default": "", "password": True}),
                "model": ([
                    "meta/llama-3.2-11b-vision-instruct",
                    "meta/llama-3.2-90b-vision-instruct",
                    "meta/llama-3.2-11b-vision",
                    "meta/llama-3.2-90b-vision"
                ], {"default": "meta/llama-3.2-11b-vision-instruct"}),
                "system_prompt_preset": ([
                    "default",
                    "women_influencer",
                    "cartoon_character",
                    "interior_design",
                    "product_shot"
                ], {"default": "default"}),
                "custom_system_prompt": ("STRING", {"default": "", "multiline": True}),
                "prompt": ("STRING", {"default": "Describe this image in detail.", "multiline": True}),
                "use_cache": ("BOOLEAN", {"default": True}),
                "skip_existing_txt": ("BOOLEAN", {"default": True}),
                "max_tokens": ("INT", {"default": 512}),
                "temperature": ("FLOAT", {"default": 1.0}),
                "top_p": ("FLOAT", {"default": 1.0}),
                "frequency_penalty": ("FLOAT", {"default": 0.0}),
                "presence_penalty": ("FLOAT", {"default": 0.0}),
                "max_retries": ("INT", {"default": 3}),
                "retry_delay": ("FLOAT", {"default": 2.0}),
            }
        }

    # -----------------------
    # image helper (single implementation)
    # -----------------------
    def _encode_image_file(self, path: str, max_dim: int = 1200) -> bytes:
        """
        Load, resize and return JPEG bytes.
        """
        try:
            img = Image.open(path).convert("RGB")
            w, h = img.size
            if max(w, h) > max_dim:
                scale = max_dim / max(w, h)
                new_size = (int(w * scale), int(h * scale))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
            from io import BytesIO
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=92, optimize=True)
            return buf.getvalue()
        except Exception as e:
            logger.error(f"Error encoding image {path}: {e}")
            return b""

    # -----------------------
    # rate-limit helper
    # -----------------------
    def _rate_limit_wait(self):
        now = time.time()
        elapsed = now - self.last_request_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self.last_request_time = time.time()

    # -----------------------
    # helper: md5 checksum for file bytes
    # -----------------------
    @staticmethod
    def _file_md5_bytes(data: bytes) -> str:
        m = hashlib.md5()
        m.update(data)
        return m.hexdigest()

    # -----------------------
    # call single (non-streaming) chat completions
    # -----------------------
    def _call_chat_completions(
        self,
        headers: Dict[str, str],
        payload: Dict,
        max_retries: int,
        retry_delay: float
    ) -> str:
        url = "https://integrate.api.nvidia.com/v1/chat/completions"
        last_exc = None
        for attempt in range(1, max_retries + 1):
            try:
                self._rate_limit_wait()
                logger.info(f"NIM request attempt {attempt}/{max_retries}")
                resp = requests.post(url, headers=headers, json=payload, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                # Extract content safely
                try:
                    content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                    return content if isinstance(content, str) else json.dumps(content)
                except Exception:
                    return json.dumps(data)
            except requests.exceptions.RequestException as e:
                last_exc = e
                logger.warning(f"Attempt {attempt} failed: {e}")
                if attempt < max_retries:
                    # Exponential backoff based on input retry_delay
                    sleep = retry_delay * (2 ** (attempt - 1))
                    logger.info(f"Retrying in {sleep:.1f}s...")
                    time.sleep(sleep)
        raise last_exc

    # -----------------------
    # main batch process
    # -----------------------
    def batch_process(
        self,
        image_directory: str,
        api_key: str,
        model: str,
        system_prompt_preset: str,
        custom_system_prompt: str,
        prompt: str,
        use_cache: bool,
        skip_existing_txt: bool,
        max_tokens: int,
        temperature: float,
        top_p: float,
        frequency_penalty: float,
        presence_penalty: float,
        max_retries: int,
        retry_delay: float
    ) -> Dict[str, Any]:
        """
        Process images in a folder and return UI update + results.
        """
        # 1. Validation
        image_directory = (image_directory or "").strip()
        if not image_directory or not os.path.isdir(image_directory):
            err = f"Error: invalid directory '{image_directory}'"
            return {"ui": {"text": [err]}, "result": (err, err)}

        api_key = (api_key or "").strip() or os.getenv("NVIDIA_API_KEY", "")
        if not api_key:
            err = "Error: NVIDIA API key missing (node input or NVIDIA_API_KEY in .env)"
            return {"ui": {"text": [err]}, "result": (err, err)}

        # 2. Setup System Prompt
        if custom_system_prompt and custom_system_prompt.strip():
            system_prompt = custom_system_prompt.strip()
        else:
            system_prompt = PRESET_PROMPTS.get(system_prompt_preset, PRESET_PROMPTS["default"])

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        # 3. Gather Images (Case Insensitive logic)
        valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
        images = []
        try:
            for f in sorted(os.listdir(image_directory)):
                if os.path.splitext(f)[1].lower() in valid_exts:
                    images.append(os.path.join(image_directory, f))
        except Exception as e:
            err = f"Error reading directory: {e}"
            return {"ui": {"text": [err]}, "result": (err, err)}

        if not images:
            msg = "No images found in directory."
            return {"ui": {"text": [msg]}, "result": (msg, msg)}

        # 4. Initialize Progress Bar
        pbar = ProgressBar(len(images))

        all_lines = []
        last_caption = ""

        # 5. Processing Loop
        for i, img_path in enumerate(images):
            fname = os.path.basename(img_path)
            txt_path = os.path.splitext(img_path)[0] + ".txt"

            # Check skip logic
            if skip_existing_txt and os.path.exists(txt_path):
                try:
                    with open(txt_path, "r", encoding="utf-8") as f:
                        caption = f.read().strip()
                    line = f"{fname} -> (skipped, exists) {caption}"
                    logger.info(f"Skipping {fname}, .txt exists")
                    all_lines.append(line)
                    last_caption = caption
                    pbar.update(1)
                    continue
                except Exception:
                    logger.warning(f"Failed to read existing .txt for {fname}; re-processing")

            try:
                # encode image bytes
                img_bytes = self._encode_image_file(img_path, max_dim=1200)
                if not img_bytes:
                    pbar.update(1)
                    continue
                    
                file_md5 = self._file_md5_bytes(img_bytes)
                cache_key = f"{model}|{system_prompt}|{prompt}|{file_md5}"

                if use_cache and cache_key in self.cache:
                    caption = self.cache[cache_key]
                    logger.info(f"Using cache for {fname}")
                else:
                    img_b64 = base64.b64encode(img_bytes).decode("utf-8")
                    messages = [
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                            ]
                        }
                    ]

                    payload = {
                        "model": model,
                        "messages": messages,
                        "max_tokens": int(max_tokens),
                        "temperature": float(temperature),
                        "top_p": float(top_p),
                        "frequency_penalty": float(frequency_penalty),
                        "presence_penalty": float(presence_penalty),
                        "stream": False,
                    }

                    caption = self._call_chat_completions(headers, payload, int(max_retries), float(retry_delay))
                    if use_cache:
                        self.cache[cache_key] = caption

                # final cleaning/trimming
                caption = (caption or "").strip() or "<no caption returned>"

                # write to txt next to image
                try:
                    with open(txt_path, "w", encoding="utf-8") as f:
                        f.write(caption)
                except Exception as e:
                    logger.warning(f"Failed to write caption for {fname}: {e}")

                line = f"{fname} -> {caption}"
                all_lines.append(line)
                last_caption = caption
                logger.info(f"Processed {fname}: OK")

            except Exception as e:
                err_msg = f"{fname} -> ERROR: {e}"
                logger.error(err_msg)
                all_lines.append(err_msg)
                last_caption = ""

            # Update progress bar per image
            pbar.update(1)

        # 6. Return Result with UI feedback
        all_captions = "\n".join(all_lines)
        return {
            "ui": {"text": [last_caption]},
            "result": (all_captions, last_caption)
        }


# ComfyUI mappings
NODE_CLASS_MAPPINGS = {
    "NvidiaCaptionerNode": NvidiaCaptionerNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NvidiaCaptionerNode": "🟨 NVIDIA Captioner"
}