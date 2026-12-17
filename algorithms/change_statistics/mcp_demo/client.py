"""List tools, or invoke one with arguments in a UTF-8 JSON file."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def connect():
    env={k:os.environ[k] for k in ("TINYCD_PYTHON","TINYCD_DIR","MCI_PYTHON","MCI_RUNTIME_DIR","WINDIR","TMP","ProgramFiles","ProgramFiles(x86)","COMSPEC") if k in os.environ}
    server=StdioServerParameters(command=sys.executable,args=[str(Path(__file__).with_name("server.py").resolve())],env=env)
    async with stdio_client(server) as (reader,writer), ClientSession(reader,writer) as session:
        await session.initialize()
        yield session


async def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool",nargs="?")
    parser.add_argument("arguments",type=Path,nargs="?")
    args=parser.parse_args()
    async with connect() as session:
        if not args.tool:
            tools=(await session.list_tools()).tools
            result=[{"name":t.name,"inputs":t.inputSchema,"outputs":t.outputSchema} for t in tools]
        else:
            if not args.arguments:
                parser.error("Pass an arguments JSON file")
            reply=await session.call_tool(args.tool,json.loads(args.arguments.read_text(encoding="utf-8-sig")))
            if reply.isError:
                raise ValueError(reply.content)
            result=reply.structuredContent
        print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    asyncio.run(main())
