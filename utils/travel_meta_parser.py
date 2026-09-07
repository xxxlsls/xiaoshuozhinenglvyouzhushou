"""旅游元数据解析器

从 Markdown 的 ## 元数据 块中提取并归一化旅游内容元数据。
兼容不同类别文档的字段命名差异（如"城市"/"目的地"、"景点名称"/"线路名称"/"住宿名称"/"文档名称"）。
"""

import re
from typing import Dict, Optional
from pathlib import Path


# ==================== 键名归一化映射 ====================
# 左边是原始 key（可能出现在 md 里），右边是规范字段名
_KEY_ALIASES = {
    # 地区字段
    "城市": "city",
    "目的地": "city",
    "地区": "city",
    # 名称字段（各类别不同叫法）
    "景点名称": "entity_name",
    "线路名称": "entity_name",
    "住宿名称": "entity_name",
    "酒店名称": "entity_name",
    "餐厅名称": "entity_name",
    "文档名称": "entity_name",
    # 通用字段
    "内容类型": "content_type",
    "主题": "topics",
}

# ==================== 值归一化映射 ====================
# 把 content_type 的变体统一成规范值
_CONTENT_TYPE_ALIASES = {
    "景点介绍": "景点介绍",
    "景点推荐": "景点介绍",
    "线路推荐": "线路推荐",
    "线路规划": "线路推荐",
    "酒店信息": "酒店信息",
    "住宿推荐": "酒店信息",
    "美食介绍": "美食推荐",
    "美食推荐": "美食推荐",
    "交通指南": "交通指南",
    "交通信息": "交通指南",
    "文化民俗": "文化民俗",
}


def parse_travel_metadata(md_content: str, file_path: Optional[str] = None) -> Dict[str, str]:
    """从 Markdown 内容中解析旅游元数据

    Args:
        md_content: Markdown 文本
        file_path: 可选的文件路径，用于派生 source_file / source_path

    Returns:
        归一化后的元数据字典，字段包括：
        - city: 城市/目的地
        - entity_name: 实体名称（景点/线路/酒店等名称）
        - content_type: 内容类型（景点介绍/线路推荐/酒店信息/美食推荐/交通指南/文化民俗）
        - topics: 主题标签
        - source_file: 来源文件名（无扩展名）
        - source_path: 来源文件路径
    """
    # ① 提取 ## 元数据 块
    meta_block = _extract_meta_block(md_content)

    # ② 解析 key-value
    raw_pairs = _parse_kv_pairs(meta_block)

    # ③ 键名归一化
    normalized = _normalize_keys(raw_pairs)

    # ④ 值归一化（主要是 content_type）
    normalized = _normalize_values(normalized)

    # ⑤ 派生字段
    if file_path:
        normalized.update(_derive_source_fields(file_path))

    return normalized


def _extract_meta_block(md_content: str) -> str:
    """提取 ## 元数据 到下一个 ## 之间的内容"""
    # 匹配 ## 元数据 开头，到下一个 ## 或文件结尾
    pattern = r"^##\s*元数据\s*\n(.*?)(?=^##|\Z)"
    match = re.search(pattern, md_content, re.MULTILINE | re.DOTALL)
    if not match:
        return ""
    return match.group(1).strip()


def _parse_kv_pairs(meta_block: str) -> Dict[str, str]:
    """解析 - key: value 格式的行"""
    pairs = {}
    for line in meta_block.split("\n"):
        line = line.strip()
        if not line.startswith("-"):
            continue
        # 去掉开头的 -
        line = line[1:].strip()
        # 按第一个 : 分割
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        if key and value:
            pairs[key] = value
    return pairs


def _normalize_keys(raw_pairs: Dict[str, str]) -> Dict[str, str]:
    """把原始 key 映射成规范字段名"""
    normalized = {}
    for raw_key, value in raw_pairs.items():
        canonical_key = _KEY_ALIASES.get(raw_key)
        if canonical_key:
            normalized[canonical_key] = value
        else:
            # 未知 key 保留原样
            normalized[raw_key] = value
    return normalized


def _normalize_values(meta: Dict[str, str]) -> Dict[str, str]:
    """归一化字段值（主要是 content_type）"""
    if "content_type" in meta:
        raw_type = meta["content_type"]
        meta["content_type"] = _CONTENT_TYPE_ALIASES.get(raw_type, raw_type)
    return meta


def _derive_source_fields(file_path: str) -> Dict[str, str]:
    """从文件路径派生 source_file 和 source_path"""
    p = Path(file_path)
    return {
        "source_file": p.stem,  # 无扩展名的文件名
        "source_path": str(p),
    }
