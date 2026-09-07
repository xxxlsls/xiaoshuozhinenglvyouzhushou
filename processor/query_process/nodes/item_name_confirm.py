"""目的地确认节点

从用户查询中提取目的地/城市名称，通过向量相似度匹配与数据库中已有目的地对齐确认。
同时提取内容类型（景点介绍/线路推荐等）用于检索过滤。
"""

import logging
import json
import re
from json import JSONDecodeError
from typing import Dict, Any, List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from processor.query_process.base import BaseNode
from processor.query_process.config import get_config
from processor.query_process.prompt import ITEM_NAME_EXTRACT_TEMPLATE
from processor.query_process.state import QueryGraphState
from utils.client.ai_clients import AIClients
from utils.client.storage_clients import StorageClients
from utils.embedding_util import generate_bge_m3_hybrid_vectors
from utils.milvus_util import create_hybrid_search_requests, execute_hybrid_search_query
from utils.mongo_history_util import get_recent_messages

logging.basicConfig(level=logging.INFO)
logger  = logging.getLogger(__name__)


class ItemNameExtractor:
    """目的地提取器：基于用户原始问题和历史对话提取目的地/城市名"""
    def __init__(self):
        self._config = get_config()


    def extract_item_name(self, original_query: str, history_text: str) -> Dict[str, Any]:
        """
        LLM 根据用户原始问题提取目的地/城市名和内容类型

        Args:
            original_query: 用户原始问题
            history_text: 格式化后的历史对话文本

        Returns:
            {"item_names": [...], "content_type": "...", "rewritten_query": "..."}
        """
        # ① 默认返回值（兜底）
        result = {"item_names":[], "content_type": "", "rewritten_query": original_query}

        # ② 获取 LLM 客户端（JSON Mode）
        llm_client = AIClients.get_openai_llm(response_format=True)
        if llm_client is None:
            return result

        # ③ 组装提示词
        human_prompt = ITEM_NAME_EXTRACT_TEMPLATE.format(
                   history_text=history_text if history_text else "暂无上下文",
                   query=original_query
               )
        system_prompt = "你是一个专业的旅游顾问助手，擅长理解用户旅行意图和提取关键信息。"

        # ④ 调用 LLM
        llm_response = llm_client.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt)
        ])

        # ⑤ 空值检查
        if not llm_response.content.strip():
            return result

        # ⑥ 清洗解析
        # 注意：_clean_parse 内部抛的是 ValueError，而 JSONDecodeError 只是它的子类，
        # 单写 except JSONDecodeError 抓不到，必须一起兜住
        try:
            parsed_result = self._clean_parse(llm_response.content)
            result["rewritten_query"] = parsed_result.get("rewritten_query") or original_query
            result["item_names"] = parsed_result.get("item_names") or []
            result["content_type"] = parsed_result.get("content_type") or ""
        except (JSONDecodeError, ValueError) as e:
            logger.error(f"清洗以及解析LLM的输出失败：{str(e)}")

        # ⑦ 返回 result
        return result

    def _clean_parse(self, llm_content: str) -> Dict[str, Any]:
        """清洗并解析 LLM 响应"""
        # ① 去掉 markdown 代码块围栏
        cleaned = re.sub(r"^```(?:json)?\s*", "", llm_content.strip())
        content = re.sub(r"\s*```$", "", cleaned)

        # ② 反序列化 + 清洗字段
        try:
            parsed_llm_result = json.loads(content)
            return {"item_names": parsed_llm_result.get("item_names", []),
                    "content_type": parsed_llm_result.get("content_type", ""),
                    "rewritten_query": parsed_llm_result.get("rewritten_query", "")}
        except JSONDecodeError as e:
            raise ValueError(f"JSON反序列LLM的输出失败：{str(e)}")


# content_type → item_name 中常见的关键词映射，用于多条高置信结果时二次消歧
_CONTENT_TYPE_KEYWORDS: Dict[str, List[str]] = {
    "酒店信息": ["住宿", "酒店", "民宿"],
    "景点介绍": ["景点", "景区", "游玩"],
    "交通指南": ["交通", "出行", "路线"],
    "美食推荐": ["美食", "小吃", "餐饮", "餐厅"],
    "线路推荐": ["线路", "行程", "游线"],
    "文化民俗": ["文化", "民俗", "风情"],
}


class ItemNameAligner:
    """商品名对齐器：向量匹配 + 评分对齐 + 分数差异过滤"""
    def __init__(self):
        self._config = get_config()


    def match_align_filter(self, item_names: List[str], content_type: str = "") -> Tuple[List[str], List[str]]:
        """执行匹配、对齐、过滤三步流程"""
        # ① 查询向量数据库
        search_result = self._match_vector(item_names)

        # ② 评分对齐（传入 content_type 辅助消歧）
        confirmed, options = self._item_name_score_align(search_result, content_type)

        # ③ 分数差异过滤（仅当 confirmed 有多个时）
        if len(confirmed) > 1:
            confirmed = self._item_name_score_filter(confirmed, search_result)

        # ④ 返回
        return confirmed, options

    def _match_vector(self, item_names: List[str]) -> List[Dict[str, Any]]:
        """根据 LLM 提取的商品名，查询向量数据库"""
        # ① 定义搜索结果
        search_results = []

        # ② 获取 milvus_client
        milvus_client = StorageClients.get_milvus_client()

        # ③ 获取嵌入模型
        embedding_model = AIClients.get_bge_m3_client()

        # ④ 生成混合向量（{"dense": [...], "sparse": [...]}，列表与 item_names 按下标一一对应）
        hybrid_embedding_result = generate_bge_m3_hybrid_vectors(embedding_model, item_names)

        # ⑤ 遍历每个商品名，执行混合检索（collection_name 用 config 里的 item_name_collection）
        collection_name = get_config().item_name_collection
        for index, extract_item_name in enumerate(item_names):
            # 5.1 创建混合检索请求（传当前商品名的稠密 + 稀疏向量）
            search_request = create_hybrid_search_requests(
                hybrid_embedding_result["dense"][index],
                hybrid_embedding_result["sparse"][index]
            )
            # 5.2 执行混合检索，单次查询只有一条结果列表，取 res[0]
            res = execute_hybrid_search_query(milvus_client, collection_name, search_request)
            # 5.3 解析成统一结构 {"matches": [{"item_name": 商品名, "score": 融合分}]}
            matches = [
                {"item_name": hit.entity.get("item_name"), "score": hit.distance}
                for hit in (res[0] if res else [])
            ]
            # 5.4 加入 search_results（顺序与 item_names 一致，携带提取名供精确匹配用）
            search_results.append({"extracted_name": extract_item_name, "matches": matches})
        # ⑥ 返回
        return search_results

    def _item_name_score_align(self, search_results: List[Dict[str, Any]], content_type: str = "") -> Tuple[List[str], List[str]]:
        """根据评分对齐商品名称（三档：高置信确认 / 中置信候选 / 低置信忽略）"""
        # ① 定义两个容器
        confirmed = []
        options = []

        # ② 遍历搜索结果
        for item_name_search_result in search_results:
            extracted_name = item_name_search_result.get("extracted_name")
            # 按分数降序排列 matches（混合检索不保证返回顺序）
            matches = sorted(item_name_search_result.get("matches"), key=lambda x: x["score"], reverse=True)

            # 2.1 高置信区（≥ 0.7）
            high = [m for m in matches if m["score"] >= 0.7]

            if high:
                # 场景 A: 高置信中存在与提取名完全匹配 → 直接确认它（最精准）
                exact = next((h for h in high if str(h["item_name"]) == extracted_name), None)
                if exact:
                    picked = exact["item_name"]
                    if picked not in confirmed:
                        confirmed.append(picked)
                # 场景 B: 只有一条高置信结果 → 直接确认它（无歧义）
                elif len(high) == 1:
                    picked = high[0]["item_name"]
                    if picked not in confirmed:
                        confirmed.append(picked)
                # 场景 C: 多条高置信且无精确匹配 → 先尝试用 content_type 消歧
                else:
                    disambiguated = self._disambiguate_by_content_type(high, content_type)
                    if disambiguated:
                        # content_type 成功消歧 → 直接确认
                        if disambiguated not in confirmed:
                            confirmed.append(disambiguated)
                    else:
                        # 无法消歧 → 前 3 条进候选让用户选
                        for h in high[:3]:
                            picked = h["item_name"]
                            if picked not in options and picked not in confirmed:
                                options.append(picked)
            else:
                # 2.2 中置信区（0.6 ≤ score < 0.7）：取前 3 条进候选；低于 0.6 直接忽略（匹配不可靠）
                mid = [m for m in matches
                       if m["score"] >= 0.6
                       and m["item_name"] not in options
                       and m["item_name"] not in confirmed]
                for m in mid[:3]:
                    options.append(m["item_name"])

        # ③ 返回（options 最多 3 个）
        return confirmed, options[:3]

    @staticmethod
    def _disambiguate_by_content_type(high_matches: List[Dict[str, Any]], content_type: str) -> str:
        """利用 content_type 关键词在多条高置信结果中消歧，返回唯一匹配名或空字符串"""
        if not content_type:
            return ""
        keywords = _CONTENT_TYPE_KEYWORDS.get(content_type, [])
        if not keywords:
            return ""
        # 在高置信结果中找包含 content_type 关键词的条目
        candidates = [
            m for m in high_matches
            if any(kw in str(m["item_name"]) for kw in keywords)
        ]
        # 恰好命中一条 → 消歧成功
        if len(candidates) == 1:
            return candidates[0]["item_name"]
        return ""


    def _item_name_score_filter(self, confirmed: List[str], search_results: List[Dict[str, Any]]):
        """分数差异过滤，剔除误判"""
        # ① 收集每个商品名的最高分数
        item_name_score = {}
        for search_result in search_results:
            for match in search_result["matches"]:
                if match["item_name"] in confirmed:
                    item_name_score[match["item_name"]] = max(item_name_score.get(match["item_name"], 0), match["score"])
        # ② 排序 + 取基准分
        sorted_item_name_score = sorted(item_name_score.items(), key=lambda x: x[1], reverse=True)
        max_item_name_score = sorted_item_name_score[0][1]

        # ③ 保留分数差 ≤ 0.15 的
        return [name for name, score in sorted_item_name_score if max_item_name_score - score <= 0.15]


class ItemNameConfirmNode(BaseNode):
    """目的地确认节点

    流程: 获取历史 → LLM提取目的地和内容类型 → 向量匹配 → 评分对齐 → 更新状态 → 历史回填
    """
    name = "item_name_confirm"

    def __init__(self):
        super().__init__(config=get_config())
        self._item_name_extractor = ItemNameExtractor()
        self._item_name_aligner = ItemNameAligner()

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # ① 获取用户的原始问题和 session_id
        original_query = state.get("original_query")
        session_id = state.get("session_id")

        # ② 获取历史对话
        chat_history = get_recent_messages(session_id, limit=10)
        history_text = "\n".join(
            f"{msg.get('role')}: {msg.get('text')}" for msg in chat_history
        )  # "role: text\n..." 格式

        # ③ 调用 LLM 提取目的地和内容类型
        clean_llm_result = self._item_name_extractor.extract_item_name(original_query, history_text)
        item_names = clean_llm_result.get("item_names") or []
        content_type = clean_llm_result.get("content_type") or ""
        rewritten_query = clean_llm_result.get("rewritten_query") or original_query

        # ④ 向量匹配 + 过滤（传入 content_type 辅助消歧）
        if item_names:
            confirmed, options = self._item_name_aligner.match_align_filter(item_names, content_type)
        else:
            confirmed, options = [], []

        # ⑤ 决策分支，更新 state
        self._decide(state, item_names, confirmed, options, rewritten_query, content_type)

        # ⑥ 历史回填
        state["history"] = chat_history


        # ⑦ 返回 state
        return state

    def _decide(self, state: QueryGraphState, item_names: List[str],
                confirmed: List[str], options: List[str], rewritten_query: str, content_type: str):
        """根据对齐结果更新 state"""
        # 设置内容类型（无论哪种分支都需要）
        state['content_type'] = content_type

        if confirmed:
            state['rewritten_query'] = rewritten_query
            state['item_names'] = confirmed
        else:
            state['rewritten_query'] = rewritten_query
            logger.info(f"目的地未高置信匹配到，跳过确认继续搜索流程。提取名: {item_names}，候选: {options}")


# ================================================================== #
#                        测试入口                                      #
# ================================================================== #

if __name__ == "__main__":
    state = {
        "original_query": "三亚有哪些必去景点",
        "session_id": "1234567890",
        "history": []
    }
    # 创建 ItemNameConfirmNode 实例
    item_name_confirm_node = ItemNameConfirmNode()
    #调用 process 并打印结果
    result = item_name_confirm_node.process(state)
    print(result)


