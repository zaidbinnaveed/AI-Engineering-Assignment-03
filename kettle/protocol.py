"""The same stdio server exercised first by raw JSON-RPC, then by the SDK."""

from contextlib import asynccontextmanager
import json
import os
import subprocess
import sys
from datetime import timedelta

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def raw_demo():
    with subprocess.Popen(
        [sys.executable, "-m", "kettle.server"], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    ) as proc:
        def exchange(method, params=None, request_id=None):
            message = {"jsonrpc": "2.0", "method": method}
            if request_id is not None:
                message["id"] = request_id
            if params is not None:
                message["params"] = params
            print("client ->", json.dumps(message))
            proc.stdin.write(json.dumps(message) + "\n")
            proc.stdin.flush()
            if request_id is None:
                return
            response = json.loads(proc.stdout.readline())
            if response.get("id") != request_id or "error" in response:
                raise RuntimeError(response)
            print("server <-", json.dumps(response))
            return response["result"]

        try:
            exchange("initialize", {
                "protocolVersion": "2025-03-26", "capabilities": {},
                "clientInfo": {"name": "kettle-raw", "version": "1.0"},
            }, 1)
            exchange("notifications/initialized")
            exchange("tools/list", {}, 2)
            exchange("tools/call", {"name": "list_documents", "arguments": {}}, 3)
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


@asynccontextmanager
async def session(*, preload=True):
    args = ["-m", "kettle.server"]
    if preload:
        args.append("--preload")
    server = StdioServerParameters(command=sys.executable, args=args,
                                   env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write, read_timeout_seconds=timedelta(minutes=5)) as client:
            initialized = await client.initialize()
            yield client, initialized


def unpack(result):
    data = result.structuredContent
    if data is not None:
        return data.get("result", data)
    return [item.text for item in result.content if item.type == "text"]


async def sdk_demo():
    async with session() as (client, initialized):
        print(f"Initialized {initialized.serverInfo.name}, MCP {initialized.protocolVersion}")
        print("Tools:", ", ".join(tool.name for tool in (await client.list_tools()).tools))
        arguments = {"query": "Are dogs permitted on the terrace?", "top_k": 1}
        print("tools/call", json.dumps({"name": "search", "arguments": arguments}))
        result = await client.call_tool("search", arguments)
        print(json.dumps(unpack(result), indent=2))
        if result.isError:
            raise RuntimeError("Search failed.")
