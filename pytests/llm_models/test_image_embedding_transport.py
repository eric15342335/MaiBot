from typing import Any, Dict, List

import socket

import httpx
import pytest

from src.config.model_configs import APIProvider, ModelInfo
from src.llm_models.exceptions import NetworkConnectionError
from src.llm_models.model_client.base_client import ImageEmbeddingRequest
from src.llm_models.model_client.openai_client import OpenaiClient
from src.llm_models.openai_compat import validate_image_embedding_transport

REJECTED = "私有网络地址允许 HTTP"


def _mock_resolve(monkeypatch: pytest.MonkeyPatch, host: str, resolved: List[str] | Exception) -> List[str]:
    """让 socket.getaddrinfo 只接受给定主机名，返回给定地址或抛出给定异常；返回实际查询过的主机名。"""
    queried: List[str] = []

    def fake_getaddrinfo(name: str, port: Any, *args: Any, **kwargs: Any) -> List[tuple]:
        queried.append(name)
        assert name == host
        if isinstance(resolved, Exception):
            raise resolved
        return [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (address, 0, 0, 0))
            if ":" in address
            else (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0))
            for address in resolved
        ]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    return queried


def _forbid_resolve(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_getaddrinfo(name: str, *args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"不应解析地址: {name}")

    monkeypatch.setattr(socket, "getaddrinfo", fail_getaddrinfo)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "base_url",
    [
        "https://api.example.com/v1",
        "http://localhost:8080/v1",
        "http://127.0.0.1:8080/v1",
        "http://10.0.0.5:8080/v1",
        "http://172.17.0.1:8080/v1",
        "http://192.168.1.2:8080/v1",
        "http://169.254.1.1/v1",
        "http://[fd00::1]:8080/v1",
        "http://[fe80::1%25eth0]/v1",
        "http://[::ffff:10.0.0.5]/v1",
        "10.0.0.5:8080/v1",
    ],
)
async def test_allows_https_localhost_and_private_ip_without_dns(
    monkeypatch: pytest.MonkeyPatch, base_url: str
) -> None:
    _forbid_resolve(monkeypatch)

    await validate_image_embedding_transport(base_url)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "base_url",
    [
        "http://8.8.8.8/v1",
        "8.8.8.8:8080/v1",
        "http://[2001:4860::1]/v1",
        "http://100.64.0.1/v1",
        "http://198.18.0.5/v1",
        "http://0.0.0.0/v1",
        "http://[::ffff:8.8.8.8]/v1",
        "http://[2002:808:808::1]/v1",
        "http://[2001:0:4136:e378:8000:63bf:3fff:fdd2]/v1",
        "http://[64:ff9b:1::808:808]/v1",
        "ftp://10.0.0.5/v1",
        "http://:8080/v1",
    ],
)
async def test_rejects_public_or_invalid_address_without_dns(monkeypatch: pytest.MonkeyPatch, base_url: str) -> None:
    _forbid_resolve(monkeypatch)

    with pytest.raises(ValueError, match=REJECTED):
        await validate_image_embedding_transport(base_url)


@pytest.mark.asyncio
async def test_allows_hostname_resolving_to_private(monkeypatch: pytest.MonkeyPatch) -> None:
    queried = _mock_resolve(monkeypatch, "embed", ["172.18.0.3", "fd00::3"])

    await validate_image_embedding_transport("http://embed:8080/v1")

    assert queried == ["embed"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resolved",
    [
        ["93.184.216.34"],
        ["172.18.0.3", "93.184.216.34"],
        ["172.18.0.3", "2001:4860::1"],
        ["198.18.0.5"],
        ["64:ff9b::5db8:d822"],
    ],
)
async def test_rejects_hostname_resolving_to_public(monkeypatch: pytest.MonkeyPatch, resolved: List[str]) -> None:
    _mock_resolve(monkeypatch, "embed.example.com", resolved)

    with pytest.raises(ValueError, match=REJECTED) as excinfo:
        await validate_image_embedding_transport("http://embed.example.com/v1")

    # 错误信息只列出不在私有网络内的地址（每组的最后一个）。
    assert f"（非私有网络地址: {resolved[-1]}）" in str(excinfo.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resolved",
    [
        socket.gaierror(socket.EAI_NONAME, "Name or service not known"),
        UnicodeError("label empty or too long"),
        [],
    ],
)
async def test_unresolvable_hostname_is_network_error(
    monkeypatch: pytest.MonkeyPatch, resolved: List[str] | Exception
) -> None:
    _mock_resolve(monkeypatch, "embed", resolved)

    with pytest.raises(NetworkConnectionError, match="主机名无法解析: embed"):
        await validate_image_embedding_transport("http://embed:8080/v1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base_url", "extra_params"),
    [
        ("http://8.8.8.8/v1", {"image_embedding_input": "{data_uri}"}),
        ("http://dashscope.aliyuncs.com/compatible-mode/v1", {}),
    ],
)
async def test_client_rejects_before_sending(
    monkeypatch: pytest.MonkeyPatch, base_url: str, extra_params: Dict[str, Any]
) -> None:
    """OpenAI 兼容路径和百炼原生路径都在发送图片前完成校验。"""
    _mock_resolve(monkeypatch, "dashscope.aliyuncs.com", ["47.93.1.1"])

    def receive(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"校验失败时不应发送请求: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(receive)) as http_client:
        monkeypatch.setattr(
            "src.llm_models.model_client.openai_client.DefaultAsyncHttpxClient", lambda **kw: http_client
        )
        client = OpenaiClient(APIProvider(name="test", api_key="test-key", base_url=base_url))
        model = ModelInfo(name="test", api_provider="test", model_type="image_embedding", model_identifier="m")
        request = ImageEmbeddingRequest(model, b"image", "image/png", "v1", extra_params)

        with pytest.raises(ValueError, match=REJECTED):
            await client.get_image_embedding(request)
