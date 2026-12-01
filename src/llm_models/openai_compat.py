from dataclasses import dataclass, field
from ipaddress import IPv4Address, IPv6Address, ip_address, ip_network
from typing import Any, Mapping, Set
from urllib.parse import urlsplit

import asyncio

from src.config.model_configs import APIProvider, OpenAICompatibleAuthType

from .exceptions import NetworkConnectionError


@dataclass(slots=True)
class OpenAICompatibleClientConfig:
    """OpenAI 兼容客户端的基础配置。"""

    api_key: str
    base_url: str
    default_headers: dict[str, str] = field(default_factory=dict)
    default_query: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class OpenAICompatibleRequestOverrides:
    """单次请求级别的附加配置。"""

    extra_headers: dict[str, str] = field(default_factory=dict)
    extra_query: dict[str, object] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)


def normalize_openai_base_url(base_url: str) -> str:
    """规范化 OpenAI 兼容接口的基础地址。

    去掉尾部斜杠和完整聊天接口的 /chat/completions 后缀，缺少协议前缀时自动补全 http://。

    Args:
        base_url: 原始基础地址。

    Returns:
        str: 规范化后的地址。
    """
    base_url = base_url.strip()
    if base_url and "://" not in base_url:
        base_url = "http://" + base_url
    parsed_url = urlsplit(base_url)
    path = parsed_url.path.rstrip("/")
    if path.endswith("/chat/completions"):
        # SDK 会追加接口路径，填写完整聊天接口地址时先还原为基础地址。
        return parsed_url._replace(path=path.removesuffix("/chat/completions")).geturl()
    return base_url.rstrip("/")


# 允许 HTTP 的私有网络：回环、RFC 1918、链路本地和 IPv6 ULA。
# 不用 is_private：它还包含 6to4、Teredo、NAT64 等会经公网转发的网段，且随 Python 版本变化。
_PRIVATE_NETWORKS = tuple(
    ip_network(network)
    for network in (
        "127.0.0.0/8",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "169.254.0.0/16",
        "::1/128",
        "fc00::/7",
        "fe80::/10",
    )
)


def _is_private_address(address: IPv4Address | IPv6Address) -> bool:
    """判断地址是否属于本机回环或私有网络，IPv4 映射的 IPv6 地址按 IPv4 地址判断。"""
    if isinstance(address, IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return any(address in network for network in _PRIVATE_NETWORKS)


async def _resolve_host_addresses(host: str) -> Set[IPv4Address | IPv6Address]:
    """在事件循环的线程池中解析主机名的全部地址；解析失败按连接异常处理，以便重试。"""
    try:
        address_infos = await asyncio.get_running_loop().getaddrinfo(host, None)
    except (OSError, UnicodeError) as exc:
        raise NetworkConnectionError(f"图片嵌入服务主机名无法解析: {host}") from exc
    if not address_infos:
        raise NetworkConnectionError(f"图片嵌入服务主机名无法解析: {host}")
    return {ip_address(sockaddr[0]) for *_, sockaddr in address_infos}


async def validate_image_embedding_transport(base_url: str) -> None:
    """图片二进制只通过 HTTPS 或本机回环、私有网络的 HTTP 地址发送。"""
    parsed = urlsplit(normalize_openai_base_url(base_url))
    if parsed.scheme == "https" and parsed.hostname:
        return
    host = parsed.hostname or ""
    detail = ""
    if parsed.scheme == "http" and host:
        if host.lower() == "localhost":
            return
        try:
            addresses = {ip_address(host)}
        except ValueError:
            addresses = await _resolve_host_addresses(host)
        public_addresses = sorted(str(address) for address in addresses if not _is_private_address(address))
        if not public_addresses:
            return
        detail = f"（非私有网络地址: {', '.join(public_addresses)}）"
    raise ValueError(f"图片嵌入服务必须使用 HTTPS；仅本机回环或私有网络地址允许 HTTP，请修改 Provider 地址{detail}")


def _build_auth_header_value(prefix: str, api_key: str) -> str:
    """构造鉴权请求头的值。

    Args:
        prefix: 请求头前缀。
        api_key: 实际密钥。

    Returns:
        str: 拼接完成的请求头值。
    """
    normalized_prefix = prefix.strip()
    if not normalized_prefix:
        return api_key
    return f"{normalized_prefix} {api_key}"


def build_openai_compatible_client_config(api_provider: APIProvider) -> OpenAICompatibleClientConfig:
    """构建 OpenAI 兼容客户端配置。

    Args:
        api_provider: API 提供商配置。

    Returns:
        OpenAICompatibleClientConfig: 可直接用于初始化 SDK 客户端的配置。
    """
    default_headers = dict(api_provider.default_headers)
    default_query: dict[str, object] = dict(api_provider.default_query)
    client_api_key = api_provider.api_key

    if not api_provider.api_key.strip():
        client_api_key = ""
    elif api_provider.auth_type == OpenAICompatibleAuthType.BEARER:
        if (
            api_provider.auth_header_name != "Authorization"
            or api_provider.auth_header_prefix.strip() != "Bearer"
        ):
            client_api_key = ""
            default_headers[api_provider.auth_header_name] = _build_auth_header_value(
                prefix=api_provider.auth_header_prefix,
                api_key=api_provider.api_key,
            )
    elif api_provider.auth_type == OpenAICompatibleAuthType.HEADER:
        client_api_key = ""
        default_headers[api_provider.auth_header_name] = _build_auth_header_value(
            prefix=api_provider.auth_header_prefix,
            api_key=api_provider.api_key,
        )
    elif api_provider.auth_type == OpenAICompatibleAuthType.QUERY:
        client_api_key = ""
        default_query[api_provider.auth_query_name] = api_provider.api_key
    elif api_provider.auth_type == OpenAICompatibleAuthType.NONE:
        client_api_key = ""

    return OpenAICompatibleClientConfig(
        api_key=client_api_key,
        base_url=normalize_openai_base_url(api_provider.base_url),
        default_headers=default_headers,
        default_query=default_query,
    )


def _extract_mapping(value: Any) -> dict[str, Any]:
    """将任意映射值规范化为普通字典。

    Args:
        value: 原始输入值。

    Returns:
        dict[str, Any]: 规范化后的字典。非映射值时返回空字典。
    """
    if isinstance(value, Mapping):
        return {str(key): item for key, item in value.items()}
    return {}


def split_openai_request_overrides(
    extra_params: Mapping[str, Any] | None,
    *,
    reserved_body_keys: set[str] | None = None,
) -> OpenAICompatibleRequestOverrides:
    """拆分单次请求中的头、查询参数和请求体扩展字段。

    Args:
        extra_params: 模型级别或请求级别的附加参数。
        reserved_body_keys: 由 SDK 原生参数承载、因此不应再进入 `extra_body` 的字段集合。

    Returns:
        OpenAICompatibleRequestOverrides: 拆分后的请求覆盖配置。
    """
    raw_params = dict(extra_params or {})
    extra_headers = _extract_mapping(raw_params.pop("headers", None))
    extra_query = _extract_mapping(raw_params.pop("query", None))
    extra_body = _extract_mapping(raw_params.pop("body", None))
    blocked_body_keys = reserved_body_keys or set()

    for key, value in raw_params.items():
        if key in blocked_body_keys:
            continue
        extra_body[key] = value

    return OpenAICompatibleRequestOverrides(
        extra_headers={key: str(value) for key, value in extra_headers.items()},
        extra_query=extra_query,
        extra_body=extra_body,
    )
