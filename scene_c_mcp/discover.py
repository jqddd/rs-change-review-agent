"""Use each service's installed SDK to query its actual stdio tool list."""
import asyncio
import json
import os
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def discover():
    allowed=("TMP","WINDIR","ProgramFiles","ProgramFiles(x86)","COMSPEC","TINYCD_DIR","TINYCD_PYTHON","MCI_RUNTIME_DIR","MCI_PYTHON")
    env={k:os.environ[k] for k in allowed if k in os.environ}
    server=StdioServerParameters(command=sys.executable,args=[sys.argv[1]],env=env)
    async with stdio_client(server) as streams, ClientSession(*streams) as session:
        await session.initialize()
        print(json.dumps([t.name for t in (await session.list_tools()).tools]))


if __name__=="__main__":
    asyncio.run(discover())
