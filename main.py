"""AstrBot 图片生成插件

让 AI 可以通过 LLM 工具调用生成图片并发送到消息平台。
支持 OpenAI DALL-E、Stable Diffusion WebUI、通用 REST API。
支持图生图（image-to-image）功能。
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from collections import defaultdict, deque
from typing import Any
from urllib.parse import urlparse

import astrbot.api.message_components as Comp
from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star, register
from astrbot.core.star.filter.command import GreedyStr

from .core.api_client import ImageAPIClient, ImageAPIError, ImagePayload

# 插件名称
PLUGIN_NAME = "astrbot_plugin_image_gen"
DEFAULT_API_TYPE = "openai_dalle"
DEFAULT_IMG2IMG_PROMPT = "根据这张图片生成一张类似风格的图"

# 安全过滤：防止 prompt 注入攻击（启用多行匹配）
INJECTION_PATTERNS = [
    re.compile(r"^(system|assistant|user|developer|tool)\s*:", re.IGNORECASE | re.MULTILINE),
    re.compile(r"<\s*/?\s*(system|assistant|user|developer|tool)\s*>", re.IGNORECASE),
    re.compile(r"\bignore\s+previous\s+instructions\b", re.IGNORECASE),
    re.compile(r"\bforget\s+(all|everything|previous)\b", re.IGNORECASE),
]


@register(
    "astrbot_plugin_image_gen",
    "AstrBot",
    "AI 图片生成插件 - 支持 OpenAI DALL-E、SD WebUI、通用 REST API、图生图",
    "0.2.0",
    "https://github.com/AstrBot/astrbot_plugin_image_gen",
)
class ImageGenPlugin(Star):
    """AI 图片生成插件

    功能：
    - 通过 @llm_tool 让 AI 自动调用生图 API
    - 通过 /imggen 命令手动生成图片
    - 支持图生图（回复图片或发送图片+描述）
    - 支持多种 API 格式
    - 内置安全防护（限流、输入验证、API Key 安全存储）
    """

    def __init__(self, context: Context, config: dict | None = None) -> None:
        super().__init__(context, config)
        self.config = config
        self._rate_lock = asyncio.Lock()
        self._rate_bucket: dict[str, deque[float]] = defaultdict(deque)
        self._api_key_cache: str | None = None
        logger.info(f"{PLUGIN_NAME} 初始化完成")

    def _cfg(self, key: str, default: Any = None) -> Any:
        """获取配置项"""
        if not self.config:
            return default
        return self.config.get(key, default)

    def _redact(self, text: str, secret: str) -> str:
        """脱敏处理，隐藏敏感信息"""
        if not secret:
            return text
        return text.replace(secret, "***")

    def _sanitize_prompt(self, prompt: str) -> str:
        """验证和清理用户输入的 prompt

        安全检查：
        1. 类型验证
        2. 空值检查
        3. 长度限制
        4. 控制字符过滤
        5. 注入攻击检测
        """
        if not isinstance(prompt, str):
            raise ValueError("prompt 必须是字符串")

        prompt = prompt.strip()
        if not prompt:
            raise ValueError("请提供图片描述")

        # 长度限制
        max_len = int(self._cfg("max_prompt_length", 500))
        if max_len > 0 and len(prompt) > max_len:
            raise ValueError(f"描述过长，最多 {max_len} 个字符")

        # 控制字符检查（允许换行和制表符）
        if any(ord(ch) < 32 and ch not in ("\n", "\t") for ch in prompt):
            raise ValueError("描述包含非法控制字符")

        # 代码块检查
        if "```" in prompt:
            raise ValueError("描述不能包含代码块")

        # 注入攻击检测
        for pattern in INJECTION_PATTERNS:
            if pattern.search(prompt):
                raise ValueError("描述被安全过滤器拦截")

        return prompt

    def _sanitize_aux_text(
        self,
        text: str,
        field_name: str,
        max_len_key: str,
        default: str = "",
    ) -> str:
        """验证和清理辅助文本输入（style/negative_prompt）"""
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise ValueError(f"{field_name} 必须是字符串")

        text = text.strip()
        if not text:
            return default

        max_len = int(self._cfg(max_len_key, 200))
        if max_len > 0 and len(text) > max_len:
            raise ValueError(f"{field_name} 过长，最多 {max_len} 个字符")

        if any(ord(ch) < 32 and ch not in ("\n", "\t") for ch in text):
            raise ValueError(f"{field_name} 包含非法控制字符")

        if "```" in text:
            raise ValueError(f"{field_name} 不能包含代码块")

        return text

    def _normalize_size(self, size: str) -> str:
        """标准化尺寸参数（包含边长限制）"""
        size = (size or "").strip()
        if not size:
            size = str(self._cfg("default_size", "1024x1024"))

        match = re.match(r"^(\d{2,5})x(\d{2,5})$", size)
        if not match:
            raise ValueError("尺寸格式无效，应为 宽x高（如 1024x1024）")

        width = int(match.group(1))
        height = int(match.group(2))

        # 边长限制检查
        min_dim = int(self._cfg("min_image_dimension", 64))
        max_dim = int(self._cfg("max_image_dimension", 4096))

        if min_dim > 0 and (width < min_dim or height < min_dim):
            raise ValueError(f"尺寸过小，最小 {min_dim}x{min_dim}")
        if max_dim > 0 and (width > max_dim or height > max_dim):
            raise ValueError(f"尺寸过大，最大 {max_dim}x{max_dim}")

        return f"{width}x{height}"

    def _normalize_count(self, count: int) -> int:
        """标准化图片数量"""
        max_images = int(self._cfg("max_images", 1))
        if max_images < 1:
            max_images = 1
        if count < 1:
            count = 1
        return min(count, max_images)

    def _strip_base64_prefix(self, data: str) -> str:
        """去除 base64 数据的前缀（如 data:image/png;base64,）"""
        if not data:
            return ""

        data = data.strip()
        if data.startswith("data:"):
            comma = data.find(",")
            if comma != -1:
                data = data[comma + 1:]

        return data.strip()

    def _estimate_base64_size(self, data: str) -> int:
        """估算 base64 数据实际字节数"""
        if not data:
            return 0
        padding = data.count("=")
        return max((len(data) * 3) // 4 - padding, 0)

    async def _extract_input_image(self, event: AstrMessageEvent) -> str | None:
        """从消息事件中提取输入图片，返回 data URL 格式

        检查顺序：
        1. 当前消息中的图片
        2. 回复/引用消息中的图片
        """
        messages = event.get_messages()

        # 1. 检查当前消息中的图片
        for comp in messages:
            if isinstance(comp, Comp.Image):
                try:
                    base64_data = await comp.convert_to_base64()
                    if base64_data:
                        return f"data:image/jpeg;base64,{base64_data}"
                except Exception as e:
                    logger.warning(f"转换图片失败: {e}")
                    continue

        # 2. 检查回复/引用消息中的图片
        for comp in messages:
            if isinstance(comp, Comp.Reply) and comp.chain:
                for reply_comp in comp.chain:
                    if isinstance(reply_comp, Comp.Image):
                        try:
                            base64_data = await reply_comp.convert_to_base64()
                            if base64_data:
                                return f"data:image/jpeg;base64,{base64_data}"
                        except Exception as e:
                            logger.warning(f"转换回复图片失败: {e}")
                            continue

        return None

    def _is_local_http_url(self, url: str) -> bool:
        """检查是否是本地 HTTP URL"""
        try:
            parsed = urlparse(url)
        except Exception:
            return False
        if parsed.scheme != "http":
            return False
        host = (parsed.hostname or "").lower()
        return host in ("localhost", "127.0.0.1", "::1")

    def _resolve_file_path(self, path: str) -> str | None:
        """仅允许从指定根目录读取文件，避免任意文件泄露"""
        if not path:
            return None
        if not self._cfg("allow_file_payload", False):
            return None

        root = str(self._cfg("allowed_file_root", "")).strip()
        if not root:
            return None

        abs_root = os.path.abspath(root)
        if not os.path.isdir(abs_root):
            return None

        candidate = path
        if not os.path.isabs(candidate):
            candidate = os.path.join(abs_root, candidate)
        abs_path = os.path.abspath(candidate)

        # 防止路径遍历攻击
        try:
            if os.path.commonpath([abs_root, abs_path]) != abs_root:
                return None
        except ValueError:
            return None

        if not os.path.isfile(abs_path):
            return None

        return abs_path

    def _payload_to_component(self, payload: ImagePayload):
        """将图片数据转换为消息组件（包含安全检查）"""
        if payload.kind == "url":
            url = payload.data
            # 检查 HTTP URL 安全性
            if url.startswith("http://") and not self._cfg("allow_insecure_image_url", False):
                if not self._is_local_http_url(url):
                    logger.warning(f"拒绝不安全的 HTTP 图片 URL: {url[:50]}...")
                    return None
            if url.startswith(("http://", "https://")):
                return Comp.Image.fromURL(url)
            return None

        if payload.kind == "base64":
            base64_str = self._strip_base64_prefix(payload.data)
            if base64_str:
                # 检查 base64 大小限制
                max_bytes = int(self._cfg("max_base64_bytes", 5 * 1024 * 1024))
                if max_bytes > 0 and self._estimate_base64_size(base64_str) > max_bytes:
                    logger.warning("base64 图片数据过大，已拒绝")
                    return None
                return Comp.Image.fromBase64(base64_str)
            return None

        if payload.kind == "file":
            # 使用安全的文件路径解析
            safe_path = self._resolve_file_path(payload.data)
            if safe_path:
                return Comp.Image.fromFileSystem(safe_path)
            return None

        return None

    async def _check_rate_limit(self, user_id: str) -> tuple[bool, int]:
        """检查用户请求频率限制

        Returns:
            (是否允许, 重试等待秒数)
        """
        limit = int(self._cfg("rate_limit_per_minute", 6))
        if limit <= 0:
            return True, 0

        now = time.monotonic()
        window = 60.0

        async with self._rate_lock:
            bucket = self._rate_bucket[user_id]

            # 清理过期记录
            while bucket and now - bucket[0] > window:
                bucket.popleft()

            # 检查是否超限
            if len(bucket) >= limit:
                retry_after = int(window - (now - bucket[0]))
                return False, max(retry_after, 1)

            # 记录本次请求
            bucket.append(now)

        return True, 0

    async def _get_api_key(self) -> str:
        """获取 API Key（优先从 KV 存储读取）

        安全策略：
        1. 如果配置中有 api_key，将其移动到 KV 存储
        2. 从 KV 存储读取 api_key
        3. 使用内存缓存减少 KV 读取
        """
        # 检查配置中是否有新设置的 key
        config_key = str(self._cfg("api_key", "") or "").strip()
        if config_key:
            # 将 key 存储到 KV 存储
            if self._cfg("store_api_key_in_kv", True):
                try:
                    await self.put_kv_data("api_key", config_key)
                    logger.info("API Key 已安全存储到 KV 存储")
                except Exception as exc:
                    logger.warning(f"存储 API Key 到 KV 失败: {exc}")

                # 尝试清除配置中的 key
                if self.config is not None:
                    try:
                        self.config["api_key"] = ""
                        if hasattr(self.config, "save_config"):
                            self.config.save_config()
                            logger.info("已从配置文件中清除 API Key")
                        else:
                            logger.warning("无法持久化清除 API Key，请手动从配置文件移除")
                    except Exception:
                        logger.warning("清除配置中的 API Key 失败")

            self._api_key_cache = config_key
            return config_key

        # 使用缓存
        if self._api_key_cache:
            return self._api_key_cache

        # 从 KV 存储读取
        if not hasattr(self, "plugin_id"):
            return ""

        try:
            stored = await self.get_kv_data("api_key", "")
        except Exception:
            return ""

        if stored:
            self._api_key_cache = stored

        return stored or ""

    def _build_api_config(self) -> dict[str, Any]:
        """构建 API 配置"""
        cfg = dict(self.config) if self.config else {}
        if "api_type" not in cfg:
            cfg["api_type"] = DEFAULT_API_TYPE
        return cfg

    async def _handle_request(
        self,
        event: AstrMessageEvent,
        prompt: str,
        size: str,
        style: str,
        negative_prompt: str,
        count: int,
        input_image_data_url: str | None = None,
    ):
        """处理图片生成请求的核心逻辑"""
        # 1. 输入验证（包含所有参数）
        try:
            prompt = self._sanitize_prompt(prompt)
            size = self._normalize_size(size)
            count = self._normalize_count(int(count))
            style = self._sanitize_aux_text(
                style,
                "风格",
                "max_style_length",
                str(self._cfg("default_style", "")),
            )
            negative_prompt = self._sanitize_aux_text(
                negative_prompt,
                "负面提示词",
                "max_negative_prompt_length",
                "",
            )
        except ValueError as exc:
            yield event.plain_result(f"❌ {exc}")
            return

        # 2. 限流检查
        ok, retry_after = await self._check_rate_limit(str(event.get_sender_id()))
        if not ok:
            yield event.plain_result(f"⏳ 请求太频繁，请 {retry_after} 秒后重试")
            return

        # 3. 检查 API 配置
        api_config = self._build_api_config()
        api_type = str(api_config.get("api_type", DEFAULT_API_TYPE)).lower()
        api_key = await self._get_api_key()

        if api_type == "openai_dalle" and not api_key:
            yield event.plain_result("❌ OpenAI API Key 未配置")
            return

        if api_type == "generic":
            auth_header = str(api_config.get("generic_auth_header", "")).strip()
            if auth_header and not api_key:
                yield event.plain_result("❌ API Key 未配置")
                return

        # 检查图生图支持
        if input_image_data_url and api_type != "openai_chat_image":
            yield event.plain_result("❌ 当前 API 类型不支持图生图，请切换为 openai_chat_image")
            return

        # 4. 调用 API 生成图片
        client = ImageAPIClient(api_config, api_key=api_key)

        try:
            images = await client.generate_images(
                prompt=prompt,
                size=size,
                style=style,
                negative_prompt=negative_prompt,
                count=count,
                input_image_data_url=input_image_data_url,
            )
        except ImageAPIError as exc:
            # 记录详细日志但不泄露给用户
            logger.error(f"图片生成失败: {self._redact(str(exc), api_key)}")
            yield event.plain_result("❌ 图片生成失败，请检查配置或稍后重试")
            return
        except Exception:
            logger.exception("图片生成时发生未知错误")
            yield event.plain_result("❌ 图片生成失败，发生内部错误")
            return

        # 5. 处理结果
        if not images:
            yield event.plain_result("❌ API 未返回图片")
            return

        # 转换为消息组件
        chain = []
        for payload in images[:count]:
            comp = self._payload_to_component(payload)
            if comp is not None:
                chain.append(comp)

        if not chain:
            yield event.plain_result("❌ 无法解析 API 返回的图片")
            return

        # 发送图片
        yield event.chain_result(chain)

    @filter.command("imggen")
    async def imggen_command(self, event: AstrMessageEvent, prompt: GreedyStr = ""):
        """生成图片命令

        用法: /imggen [-s 比例] <图片描述>
              回复图片后发送 /imggen [描述] 进行图生图
        示例: /imggen 一只可爱的小猫在草地上玩耍
              /imggen -s 16:9 一片美丽的风景
              /imggen -s 9:16 一个人物立绘
        """
        prompt_str = str(prompt).strip()

        # 提取输入图片（当前消息或回复消息中的图片）
        input_image_data_url = None
        try:
            input_image_data_url = await self._extract_input_image(event)
        except Exception as e:
            logger.warning(f"提取输入图片失败: {e}")

        # 解析 -s 参数
        size_hint = ""
        size_match = re.match(r"^-s\s+(\d+:\d+|\d+x\d+)(?:\s+(.*))?$", prompt_str, re.DOTALL)
        if size_match:
            ratio = size_match.group(1)
            prompt_str = (size_match.group(2) or "").strip()
            size_hint = f"，图片比例为 {ratio}"

        # 如果没有 prompt 也没有输入图片，显示帮助
        if not prompt_str and not input_image_data_url:
            yield event.plain_result(
                "🎨 图片生成命令\n\n"
                "用法: /imggen [-s 比例] <图片描述>\n"
                "图生图: 回复图片后发送 /imggen [描述]\n\n"
                "示例:\n"
                "  /imggen 一只可爱的小猫在草地上玩耍\n"
                "  /imggen -s 16:9 一片美丽的风景\n"
                "  /imggen -s 9:16 一个人物立绘\n"
                "  [回复图片] /imggen 将这张图片转换为油画风格\n\n"
                "支持的比例: 1:1, 16:9, 9:16, 4:3, 3:4, 21:9 等"
            )
            return

        # 图生图模式：如果有图片但没有描述，使用默认提示
        if not prompt_str and input_image_data_url:
            prompt_str = str(self._cfg("default_img2img_prompt", DEFAULT_IMG2IMG_PROMPT))

        final_prompt = prompt_str + size_hint

        async for result in self._handle_request(
            event=event,
            prompt=final_prompt,
            size="",
            style="",
            negative_prompt="",
            count=1,
            input_image_data_url=input_image_data_url,
        ):
            yield result

    @filter.llm_tool(name="generate_image")
    async def generate_image_tool(
        self,
        event: AstrMessageEvent,
        prompt: str,
        size: str = "",
        style: str = "",
        negative_prompt: str = "",
        count: int = 1,
    ):
        """根据描述生成图片。当用户要求生成、绘制、画图时使用此工具。

        Args:
            prompt(string): 图片描述，详细描述你想生成的图片内容
            size(string): 图片尺寸，格式为 宽x高，如 1024x1024。留空使用默认值
            style(string): 可选的风格提示
            negative_prompt(string): 可选的负面提示词（用于 SD WebUI）
            count(number): 生成的图片数量
        """
        async for result in self._handle_request(
            event=event,
            prompt=prompt,
            size=size,
            style=style,
            negative_prompt=negative_prompt,
            count=count,
        ):
            yield result
