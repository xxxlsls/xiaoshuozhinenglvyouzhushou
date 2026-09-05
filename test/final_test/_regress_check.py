"""针对性回归测试：验证 rerank / answer_output 四处修复"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()

from processor.query_process.nodes.answer_output import AnswerOutputNode
from processor.query_process.nodes.rerank import RerankNode

_LINES = []
PASS = []
FAIL = []


def say(text=""):
    _LINES.append(str(text))
    print(text)


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    say(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -> ' + detail) if detail else ''}")


ans = AnswerOutputNode()
rr = RerankNode()

say("=" * 70)
say("Bug C: doc_entry 曾写在内层循环里 -> 元信息全空时 NameError / 沿用上一篇")
say("=" * 70)
# 第一篇元信息全空，第二篇正常。修复前：第一篇 doc_entry 未定义 -> NameError
docs_no_meta = [
    {"content": "AAA"},
    {"content": "BBB", "source": "local", "title": "T2", "score": 0.5},
]
try:
    text, left = ans._format_reranked_docs(docs_no_meta, 10000)
    check("元信息全空的文档不再抛 NameError", True)
    check("第一篇内容正确（未沿用第二篇）", "AAA" in text and text.index("AAA") < text.index("BBB"),
          repr(text[:60]))
except NameError as e:
    check("元信息全空的文档不再抛 NameError", False, str(e))

say("")
say("=" * 70)
say("Bug D: str(None) == 'None' 被当成有效值拼进提示词")
say("=" * 70)
docs_none = [{
    "content": "网络文档内容", "title": "网页标题",
    "chunk_id": None, "url": "https://x.com", "source": "web", "score": None,
}]
text, _ = ans._format_reranked_docs(docs_none, 10000)
say(f"  实际输出: {text.splitlines()[0]}")
check("chunk_id=None 不再产生 [chunk_id=None]", "[chunk_id=None]" not in text)
check("score=None 不再产生 [score=None]", "[score=None]" not in text)
check("有效字段仍然保留", "[source=web]" in text and "[url=https://x.com]" in text)

say("")
say("=" * 70)
say("Bug E: char_budget -= used_chars 造成二次方式消耗，提前截断")
say("=" * 70)
# 9 篇各 500 字符 = 4500，预算 8000 应当全部装下
docs_many = [{"content": "x" * 500, "source": "local", "title": f"T{i}"} for i in range(9)]
text, left = ans._format_reranked_docs(docs_many, 8000)
kept = len([s for s in text.split("\n\n") if s.strip()])
say(f"  预算 8000 / 实际用量 {9 * 501} -> 保留 {kept} 篇, 剩余预算 {left}")
check("9 篇全部装下（修复前约在第 5 篇被截断）", kept == 9, f"kept={kept}")
check("剩余预算为线性扣减", left == 8000 - 9 * 501, f"left={left}, 期望 {8000 - 9 * 501}")

# 预算真的不够时必须截断
text2, left2 = ans._format_reranked_docs(docs_many, 1200)
kept2 = len([s for s in text2.split("\n\n") if s.strip()])
check("预算不足时仍然会截断", kept2 < 9 and left2 >= 0, f"kept={kept2}, left={left2}")

say("")
say("=" * 70)
say("Bug E2: _format_chat_history 原先完全不检查预算")
say("=" * 70)
hist = [{"role": "user", "text": "y" * 300}, {"role": "assistant", "text": "z" * 300}] * 5
htext, hleft = ans._format_chat_history(hist, 1000)
hlines = len([s for s in htext.split("\n") if s.strip()])
say(f"  预算 1000 -> 保留 {hlines} 条, 剩余 {hleft}")
check("历史对话受预算约束", hleft >= 0 and hlines < 10, f"lines={hlines}, left={hleft}")

say("")
say("=" * 70)
say("Bug A: Reranker 降级 score=None 时 _cliff_cutoff 曾抛 TypeError")
say("=" * 70)
degraded = [{"content": f"c{i}", "score": None} for i in range(6)]
try:
    out = rr._cliff_cutoff(degraded)
    check("score 全为 None 不再抛 TypeError", True, f"返回 {len(out)} 篇")
except TypeError as e:
    check("score 全为 None 不再抛 TypeError", False, str(e))

say("")
say("=" * 70)
say("Bug B: lower_bound 兜底被注释掉，rerank_min_top_k 成了死配置")
say("=" * 70)
say(f"  config: max_top_k={rr.config.rerank_max_top_k} "
    f"min_top_k={rr.config.rerank_min_top_k} gap_abs={rr.config.rerank_gap_abs}")
# 构造在第 1 位就出现大断崖的分数序列
cliff = [{"content": f"c{i}", "score": s} for i, s in
         enumerate([0.99, 0.20, 0.19, 0.18, 0.17, 0.16])]
out = rr._cliff_cutoff(cliff)
say(f"  断崖在位置 1（gap=0.79）-> 实际返回 {len(out)} 篇")
check(f"至少返回 min_top_k={rr.config.rerank_min_top_k} 篇",
      len(out) >= min(rr.config.rerank_min_top_k, len(cliff)), f"got={len(out)}")

say("")
say("=" * 70)
say(f"总计: {len(PASS)} PASS / {len(FAIL)} FAIL")
if FAIL:
    say("失败项: " + ", ".join(FAIL))
say("=" * 70)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_regress_out.txt"), "w",
          encoding="utf-8") as f:
    f.write("\n".join(_LINES))

sys.exit(1 if FAIL else 0)
