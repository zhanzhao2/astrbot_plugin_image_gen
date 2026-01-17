"""图片生成 API 客户端模块

支持多种 API 格式：
- OpenAI DALL-E（及兼容 API）
- OpenAI Chat Completions 图片生成（Gemini 等）
- Stable Diffusion WebUI
- 通用 REST API

安全特性：
- URL 协议验证（限制非 TLS 连接）
- 响应体大小限制（防止内存 DoS）
- 超时控制
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import aiohttp


@dataclass(frozen=True)
class ImagePayload:
    """图片数据载体"""
    kind: str  # "url", "base64", "file"
    data: str


class ImageAPIError(RuntimeError):
    """图片 API 错误（不应泄露敏感信息）"""
    pass


class ImageAPIClient:
    """图片生成 API 客户端

    支持 OpenAI DALL-E、OpenAI Chat Completions 图片生成、SD WebUI、通用 REST API
    """

    def __init__(self, config: dict[str, Any], api_key: str) -> None:
        self._config = config
        self._api_key = api_key
        timeout_sec = float(self._config.get("request_timeout_sec", 120))
        self._timeout = aiohttp.ClientTimeout(total=timeout_sec)
        self._trust_env = bool(self._config.get("trust_env", False))  # 默认关闭

    def _validate_url(self, url: str) -> None:
        """验证 URL 安全性"""
        try:
            parsed = urlparse(url)
        except Exception:
            raise ImageAPIError("API 地址格式无效")

        if parsed.scheme not in ("http", "https"):
            raise ImageAPIError("API 地址必须以 http:// 或 https:// 开头")

        # 限制非 TLS 连接
        if parsed.scheme == "http":
            if bool(self._config.get("allow_insecure_http", False)):
                return
            host = (parsed.hostname or "").lower()
            if host not in ("localhost", "127.0.0.1", "::1"):
                raise ImageAPIError("不允许使用不安全的 HTTP 地址（仅允许 localhost）")

    async def generate_images(
        self,
        *,
        prompt: str,
        size: str,
        style: str,
        negative_prompt: str,
        count: int,
        input_image_data_url: str | None = None,
    ) -> list[ImagePayload]:
        """生成图片的统一入口"""
        api_type = str(self._config.get("api_type", "openai_dalle")).lower()

        if api_type == "openai_dalle":
            return await self._generate_openai(
                prompt=prompt,
                size=size,
                style=style,
                count=count,
            )
        elif api_type == "openai_chat_image":
            return await self._generate_openai_chat_image(
                prompt=prompt,
                count=count,
                input_image_data_url=input_image_data_url,
            )
        elif api_type == "sd_webui":
            return await self._generate_sd_webui(
                prompt=prompt,
                size=size,
                negative_prompt=negative_prompt,
                count=count,
            )
        elif api_type == "generic":
            return await self._generate_generic(
                prompt=prompt,
                size=size,
                style=style,
                negative_prompt=negative_prompt,
                count=count,
            )
        else:
            raise ImageAPIError(f"不支持的 api_type: {api_type}")

    async def _generate_openai(
        self,
        *,
        prompt: str,
        size: str,
        style: str,
        count: int,
    ) -> list[ImagePayload]:
        """OpenAI DALL-E 格式 API"""
        base_url = str(self._config.get("openai_base_url", "")).strip()
        api_path = str(self._config.get("openai_api_path", "/images/generations")).strip()
        url = _join_url(base_url, api_path)

        if not url:
            raise ImageAPIError("OpenAI API 地址未配置")

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict[str, Any] = {
            "prompt": prompt,
            "n": count,
            "size": size,
        }

        model = str(self._config.get("openai_model", "")).strip()
        if model:
            payload["model"] = model

        if style:
            payload["style"] = style

        response_format = str(self._config.get("openai_response_format", "auto")).strip()
        if response_format in ("url", "b64_json"):
            payload["response_format"] = response_format

        data = await self._request_json("POST", url, headers, payload)
        items = data.get("data", [])
        images: list[ImagePayload] = []

        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                # 优先检查 URL
                url_item = item.get("url")
                if isinstance(url_item, str) and url_item:
                    images.append(ImagePayload(kind="url", data=url_item))
                    continue
                # 检查 base64
                b64_item = item.get("b64_json") or item.get("base64")
                if isinstance(b64_item, str) and b64_item:
                    images.append(ImagePayload(kind="base64", data=b64_item))

        return images

    async def _generate_openai_chat_image(
        self,
        *,
        prompt: str,
        count: int,
        input_image_data_url: str | None = None,
    ) -> list[ImagePayload]:
        """OpenAI Chat Completions 图片生成格式

        用于 Gemini 等通过 chat completions 接口生成图片的模型。
        图片以 markdown data URL 格式嵌入在响应 content 中。
        支持图生图（传入 input_image_data_url）。
        """
        base_url = str(self._config.get("openai_base_url", "")).strip()
        # 默认使用 /chat/completions 端点
        api_path = str(self._config.get("openai_chat_api_path", "/chat/completions")).strip()
        url = _join_url(base_url, api_path)

        if not url:
            raise ImageAPIError("OpenAI API 地址未配置")

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        # 构建消息内容
        if input_image_data_url:
            # 多模态格式：文本 + 图片
            message_content: list[dict[str, Any]] = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": input_image_data_url}},
            ]
        else:
            # 纯文本格式
            message_content = prompt  # type: ignore

        payload: dict[str, Any] = {
            "messages": [{"role": "user", "content": message_content}],
        }

        model = str(self._config.get("openai_model", "")).strip()
        if model:
            payload["model"] = model

        # 部分 API 支持 n 参数生成多张图片
        if count > 1:
            payload["n"] = count

        data = await self._request_json("POST", url, headers, payload)
        choices = data.get("choices", [])
        images: list[ImagePayload] = []

        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                message = choice.get("message")
                if not isinstance(message, dict):
                    continue
                content = message.get("content", "")
                # content 可能是字符串或列表（content parts）
                if isinstance(content, str) and content:
                    # 从 markdown 内容中提取 data URL 图片
                    for data_url in _extract_markdown_image_data_urls(content):
                        images.append(ImagePayload(kind="base64", data=data_url))
                elif isinstance(content, list):
                    # 处理 content parts 格式
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        # 检查 image_url 类型的 part
                        if part.get("type") == "image_url":
                            image_url = part.get("image_url", {})
                            if isinstance(image_url, dict):
                                img_url = image_url.get("url", "")
                                if isinstance(img_url, str) and img_url.startswith("data:image/"):
                                    images.append(ImagePayload(kind="base64", data=img_url))
                        # 检查 text 类型的 part（可能包含 markdown 图片）
                        elif part.get("type") == "text":
                            text = part.get("text", "")
                            if isinstance(text, str) and text:
                                for data_url in _extract_markdown_image_data_urls(text):
                                    images.append(ImagePayload(kind="base64", data=data_url))

        return images

    async def _generate_sd_webui(
        self,
        *,
        prompt: str,
        size: str,
        negative_prompt: str,
        count: int,
    ) -> list[ImagePayload]:
        """Stable Diffusion WebUI API"""
        url = str(self._config.get("sd_webui_url", "")).strip()
        if not url:
            raise ImageAPIError("SD WebUI API 地址未配置")

        width, height = _parse_size(size)

        payload: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt or str(self._config.get("sd_negative_prompt", "")),
            "steps": int(self._config.get("sd_steps", 20)),
            "sampler_name": str(self._config.get("sd_sampler_name", "Euler")),
            "width": width,
            "height": height,
            "cfg_scale": float(self._config.get("sd_cfg_scale", 7)),
            "seed": int(self._config.get("sd_seed", -1)),
            "batch_size": count,
        }

        if bool(self._config.get("sd_enable_hr", False)):
            payload["enable_hr"] = True
            payload["hr_scale"] = float(self._config.get("sd_hr_scale", 2))

        headers = {"Content-Type": "application/json"}
        auth_header = str(self._config.get("sd_auth_header", "")).strip()
        if auth_header and self._api_key:
            prefix = str(self._config.get("sd_auth_prefix", "Bearer")).strip()
            headers[auth_header] = f"{prefix} {self._api_key}".strip() if prefix else self._api_key

        data = await self._request_json("POST", url, headers, payload)
        images = data.get("images", [])

        if not images:
            return []

        results: list[ImagePayload] = []
        if isinstance(images, list):
            for item in images:
                if isinstance(item, str) and item:
                    results.append(ImagePayload(kind="base64", data=item))

        return results

    async def _generate_generic(
        self,
        *,
        prompt: str,
        size: str,
        style: str,
        negative_prompt: str,
        count: int,
    ) -> list[ImagePayload]:
        """通用 REST API"""
        url = str(self._config.get("generic_url", "")).strip()
        if not url:
            raise ImageAPIError("通用 API 地址未配置")

        method = str(self._config.get("generic_method", "POST")).upper().strip()

        # 解析请求头
        headers = _safe_json_loads(
            self._config.get("generic_headers_json", ""),
            "generic_headers_json",
        )
        if headers is None:
            headers = {}
        if not isinstance(headers, dict):
            raise ImageAPIError("generic_headers_json 必须是 JSON 对象")

        # 添加认证头
        auth_header = str(self._config.get("generic_auth_header", "")).strip()
        if auth_header and self._api_key:
            prefix = str(self._config.get("generic_auth_prefix", "Bearer")).strip()
            headers[auth_header] = f"{prefix} {self._api_key}".strip() if prefix else self._api_key

        # 解析请求体模板
        body_template = str(self._config.get("generic_body_json", "")).strip()
        if body_template:
            body = _safe_json_loads(body_template, "generic_body_json")
        else:
            body = {"prompt": "{prompt}"}

        # 应用模板变量
        mapping = {
            "prompt": prompt,
            "size": size,
            "style": style,
            "negative_prompt": negative_prompt,
            "count": str(count),
        }
        payload = _apply_template(body, mapping)

        response_type = str(self._config.get("generic_response_type", "url")).strip()

        # 处理二进制响应
        if response_type == "binary":
            binary = await self._request_binary(method, url, headers, payload)
            encoded = base64.b64encode(binary).decode("ascii")
            return [ImagePayload(kind="base64", data=encoded)]

        # 处理 JSON 响应
        data = await self._request_json(method, url, headers, payload)
        path = str(self._config.get("generic_response_path", "")).strip()
        value = _extract_json_path(data, path) if path else data

        return _normalize_generic_response(value, response_type)

    async def _request_json(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        payload: Any,
    ) -> dict[str, Any]:
        """发送请求并解析 JSON 响应（包含大小限制）"""
        self._validate_url(url)
        max_bytes = int(self._config.get("max_json_bytes", 2 * 1024 * 1024))

        connector = aiohttp.TCPConnector(
            ssl=not url.startswith("http://"),
            limit=10,
            limit_per_host=5,
        )

        async with aiohttp.ClientSession(
            timeout=self._timeout,
            trust_env=self._trust_env,
            connector=connector,
        ) as session:
            if method == "GET":
                req = session.request(method, url, headers=headers, params=payload)
            else:
                req = session.request(method, url, headers=headers, json=payload)

            async with req as resp:
                if resp.status >= 400:
                    # 不泄露完整响应内容，只返回状态码
                    raise ImageAPIError(f"API 请求失败: HTTP {resp.status}")

                try:
                    raw = await _read_limited(resp, max_bytes)
                    charset = resp.charset or "utf-8"
                    data = json.loads(raw.decode(charset, errors="replace"))
                except ImageAPIError:
                    raise
                except Exception as exc:
                    raise ImageAPIError("解析 JSON 响应失败") from exc

                if not isinstance(data, dict):
                    raise ImageAPIError("JSON 响应不是对象类型")

                return data

    async def _request_binary(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        payload: Any,
    ) -> bytes:
        """发送请求并返回二进制响应（包含大小限制）"""
        self._validate_url(url)
        max_bytes = int(self._config.get("max_binary_bytes", 10 * 1024 * 1024))

        connector = aiohttp.TCPConnector(
            ssl=not url.startswith("http://"),
            limit=10,
            limit_per_host=5,
        )

        async with aiohttp.ClientSession(
            timeout=self._timeout,
            trust_env=self._trust_env,
            connector=connector,
        ) as session:
            if method == "GET":
                req = session.request(method, url, headers=headers, params=payload)
            else:
                req = session.request(method, url, headers=headers, json=payload)

            async with req as resp:
                if resp.status >= 400:
                    raise ImageAPIError(f"API 请求失败: HTTP {resp.status}")

                return await _read_limited(resp, max_bytes)


async def _read_limited(resp: aiohttp.ClientResponse, max_bytes: int) -> bytes:
    """读取响应体并限制最大字节数（防止内存 DoS）"""
    if max_bytes <= 0:
        return await resp.read()

    # 先检查 Content-Length
    content_length = resp.content_length
    if content_length is not None and content_length > max_bytes:
        raise ImageAPIError("响应体过大")

    # 流式读取并检查大小
    chunks: list[bytes] = []
    total = 0
    async for chunk in resp.content.iter_chunked(65536):
        total += len(chunk)
        if total > max_bytes:
            raise ImageAPIError("响应体过大")
        chunks.append(chunk)

    return b"".join(chunks)


def _safe_json_loads(raw: str, field_name: str) -> Any:
    """安全解析 JSON"""
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ImageAPIError(f"{field_name} 配置的 JSON 格式无效") from exc


def _apply_template(value: Any, mapping: dict[str, str]) -> Any:
    """递归应用模板变量"""
    if isinstance(value, dict):
        return {k: _apply_template(v, mapping) for k, v in value.items()}
    if isinstance(value, list):
        return [_apply_template(v, mapping) for v in value]
    if isinstance(value, str):
        result = value
        for key, val in mapping.items():
            result = result.replace(f"{{{key}}}", val)
        return result
    return value


def _normalize_generic_response(value: Any, response_type: str) -> list[ImagePayload]:
    """标准化通用 API 响应"""
    items = value if isinstance(value, list) else [value]
    results: list[ImagePayload] = []

    for item in items:
        if not isinstance(item, str):
            continue
        if response_type == "url":
            results.append(ImagePayload(kind="url", data=item))
        elif response_type == "base64":
            results.append(ImagePayload(kind="base64", data=item))
        elif response_type == "file":
            results.append(ImagePayload(kind="file", data=item))

    return results


def _extract_json_path(data: Any, path: str) -> Any:
    """提取 JSON 路径的值（如 data[0].url）"""
    if not path:
        return data

    tokens = _parse_path(path)
    cur = data

    for token in tokens:
        if isinstance(token, int):
            if not isinstance(cur, list) or token >= len(cur):
                raise ImageAPIError("响应路径与 JSON 结构不匹配")
            cur = cur[token]
        else:
            if not isinstance(cur, dict) or token not in cur:
                raise ImageAPIError("响应路径与 JSON 结构不匹配")
            cur = cur[token]

    return cur


def _parse_path(path: str) -> list[Any]:
    """解析 JSON 路径为 token 列表"""
    tokens = []
    for match in re.finditer(r"(\w+)|\[(\d+)\]", path):
        if match.group(1):
            tokens.append(match.group(1))
        else:
            tokens.append(int(match.group(2)))
    return tokens


def _join_url(base: str, path: str) -> str:
    """拼接 URL"""
    if not base:
        return path
    if not path:
        return base
    if base.endswith("/") and path.startswith("/"):
        return base[:-1] + path
    if not base.endswith("/") and not path.startswith("/"):
        return base + "/" + path
    return base + path


def _parse_size(size: str) -> tuple[int, int]:
    """解析尺寸字符串（如 1024x1024）"""
    match = re.match(r"^(\d{2,5})x(\d{2,5})$", size.strip())
    if not match:
        raise ImageAPIError("尺寸格式无效，应为 宽x高")

    width = int(match.group(1))
    height = int(match.group(2))
    return width, height


def _extract_markdown_image_data_urls(content: str) -> list[str]:
    """从 markdown 文本中提取 data URL 图片

    支持以下格式：
    - ![alt](data:image/jpeg;base64,...)
    - ![](data:image/png;base64,...)
    - 裸露的 data:image/...;base64,...
    """
    if not content:
        return []

    results: list[str] = []

    # 优先匹配 markdown 图片语法: ![...](data:image/...)
    markdown_pattern = r"!\[[^\]]*\]\((data:image/[^)]+)\)"
    for match in re.finditer(markdown_pattern, content, flags=re.IGNORECASE):
        data_url = match.group(1).strip()
        if data_url:
            results.append(data_url)

    # 如果没找到 markdown 格式，尝试匹配裸露的 data URL
    if not results:
        bare_pattern = r"(data:image/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=]+)"
        for match in re.finditer(bare_pattern, content, flags=re.IGNORECASE):
            data_url = match.group(1).strip()
            if data_url:
                results.append(data_url)

    return results
