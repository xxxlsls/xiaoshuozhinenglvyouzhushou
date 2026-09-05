"""端到端冒烟测试：用知识库中真实存在的商品，覆盖全部 7 个节点"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()

from processor.query_process.base import setup_logging

setup_logging()

# 把全量日志落到 UTF-8 文件，避开 PowerShell 控制台 GBK 乱码
import logging

_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_smoke_log.txt")
_fh = logging.FileHandler(_LOG_PATH, mode="w", encoding="utf-8")
_fh.setFormatter(logging.Formatter("%(name)s - %(levelname)s - %(message)s"))
logging.getLogger().addHandler(_fh)
logging.getLogger().setLevel(logging.INFO)

from processor.query_process.main_graph import query_app
from utils.task_util import get_task_result

TASK_ID = "smoke_task_002"
SESSION_ID = "smoke_session_002"
QUERY = "华为擎云 L540 的 BIOS 密码有什么作用？"

_LINES = []


def say(text=""):
    _LINES.append(str(text))
    print(text)


state = {
    "original_query": QUERY,
    "session_id": SESSION_ID,
    "task_id": TASK_ID,
    "is_stream": False,
}

say("=" * 70)
say(f"[SMOKE] query = {QUERY}")
say("=" * 70)

try:
    result = query_app.invoke(state)
except Exception as e:
    say(f"[SMOKE-FAIL] {type(e).__name__}: {e}")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_smoke_out.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_LINES))
    sys.exit(1)

say("=" * 70)
say(f"item_names       = {result.get('item_names')}")
say(f"rewritten_query  = {result.get('rewritten_query')}")
say(f"history          = {len(result.get('history') or [])}")
say(f"embedding_chunks = {len(result.get('embedding_chunks') or [])}")
say(f"hyde_chunks      = {len(result.get('hyde_embedding_chunks') or [])}")
say(f"web_search_docs  = {len(result.get('web_search_docs') or [])}")
say(f"rrf_chunks       = {len(result.get('rrf_chunks') or [])}")
for i, d in enumerate(result.get('rrf_chunks') or [], 1):
    say(f"   rrf[{i}] keys={sorted(d.keys())} content_len={len((d.get('content') or ''))} title={d.get('title')!r}")
for i, d in enumerate(result.get('web_search_docs') or [], 1):
    say(f"   web[{i}] keys={sorted(d.keys())} snippet_len={len((d.get('snippet') or ''))} title={d.get('title')!r} url={(d.get('url') or '')[:40]!r}")
say(f"reranked_docs    = {len(result.get('reranked_docs') or [])}")
for i, d in enumerate(result.get('reranked_docs') or [], 1):
    say(f"   [{i}] score={d.get('score')} source={d.get('source')} title={d.get('title')!r}")
say(f"task_result      = {get_task_result(TASK_ID, 'answer', '')[:100]}")
say("-" * 70)
say(f"answer           = {(result.get('answer') or '')[:600]}")
say("=" * 70)
say("SMOKE_OK")

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_smoke_out.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(_LINES))
