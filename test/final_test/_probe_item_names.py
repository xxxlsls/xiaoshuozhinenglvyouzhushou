"""探针：查看 kb_item_names_v1 里到底有哪些商品名，以及对齐分数的真实分布"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()

from utils.client.storage_clients import StorageClients
from utils.client.ai_clients import AIClients
from utils.embedding_util import generate_bge_m3_hybrid_vectors
from utils.milvus_util import create_hybrid_search_requests, execute_hybrid_search_query
from processor.query_process.config import get_config

cfg = get_config()
milvus = StorageClients.get_milvus_client()
coll = cfg.item_name_collection

_LINES = []


def say(text=""):
    _LINES.append(str(text))
    print(text)


def flush():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_probe_out.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(_LINES))


rows = milvus.query(collection_name=coll, filter="", output_fields=["item_name"], limit=200)
names = sorted({r.get("item_name") for r in rows if r.get("item_name")})
say(f"[{coll}] 共 {len(names)} 个商品名:")
for n in names:
    say(f"  - {n}")

say("=" * 70)
probes = ["RS-12 数字万用表", "万用表", "数字万用表"]
if names:
    probes.insert(0, names[0])

model = AIClients.get_bge_m3_client()
vec = generate_bge_m3_hybrid_vectors(model, probes)

for i, p in enumerate(probes):
    req = create_hybrid_search_requests(vec["dense"][i], vec["sparse"][i])
    res = execute_hybrid_search_query(milvus, coll, req)
    hits = res[0] if res else []
    say(f"\n探针 {p!r} -> {len(hits)} 条命中")
    for h in hits[:5]:
        say(f"    score={h.distance:.6f}  item_name={h.entity.get('item_name')!r}")

say("PROBE_OK")
flush()
