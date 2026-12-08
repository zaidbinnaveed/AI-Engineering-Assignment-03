"""Expose the starter project's three café tools over MCP stdio."""

from functools import cache
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from .retrieval import Corpus, DOCUMENTS

server = FastMCP("wandering-kettle")


@cache
def corpus():
    return Corpus()


@server.tool()
def search(
    query: Annotated[str, Field(min_length=1, max_length=500)],
    top_k: Annotated[int, Field(ge=1, le=10)] = 3,
) -> list[dict]:
    """Find targeted café passages by meaning. Search one topic at a time."""
    return corpus().search(query, top_k)


@server.tool()
def list_documents() -> list[str]:
    """List the reference filenames, including FAQ, menus and allergen guide."""
    return list(corpus().documents)


@server.tool()
def get_document(name: Annotated[str, Field(examples=sorted(path.name for path in DOCUMENTS.glob("*.txt")))]) -> dict[str, str]:
    """Read the complete reference by exact filename, e.g. faq.txt for animal policy."""
    try:
        return {"source": name, "text": corpus().documents[name]}
    except KeyError:
        raise ValueError(f"Unknown document: {name!r}") from None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preload", action="store_true",
                        help="Build the index before starting the MCP event loop.")
    if parser.parse_args().preload:
        _ = corpus().sections
    server.run(transport="stdio")
