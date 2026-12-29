"""Register only the original RGB BiFA services with a relocated checkpoint root."""
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from mcp_services.multidomain import server

server.ROOT = Path(sys.argv[2])
server.mcp = server.FastMCP("rs_multidomain_candidates")
server.register_bifa("sysu", "SYSU-CD", 256, "mixed_landcover_change")
server.register_bifa("dsifn", "DSIFN-CD", 512, "mixed_landcover_change")
server.register_bifa("clcd", "CLCD", 512, "cropland_change")
server.mcp.run(transport="stdio")
