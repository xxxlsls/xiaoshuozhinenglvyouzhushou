"""旅游元数据抽取节点

从 Markdown 的 ## 元数据 块中解析旅游领域元数据（城市、内容类型、实体名称等），
并将这些字段回填到每个 chunk 中，供后续检索过滤和答案溯源使用。
"""

import json
import os
from typing import Dict, Any

from processor.import_process.base import BaseNode, setup_logging
from processor.import_process.state import ImportGraphState
from processor.import_process.exceptions import StateFieldError
from utils.travel_meta_parser import parse_travel_metadata


class TravelMetaExtractNode(BaseNode):
    """旅游元数据抽取节点

    流程: 校验输入 → 解析元数据 → 回填到每个 chunk → 备份 → 返回状态更新
    """

    name: str = "travel_meta_extract_node"

    def process(self, state: ImportGraphState) -> Dict[str, Any]:
        # ① 校验输入
        md_content, file_title, chunks, file_path = self._validate_state(state)

        # ② 解析元数据
        travel_meta = parse_travel_metadata(md_content, file_path=file_path)
        city = travel_meta.get("city", "")
        content_type = travel_meta.get("content_type", "")
        entity_name = travel_meta.get("entity_name", file_title)
        source_file = travel_meta.get("source_file", file_title)
        source_path = travel_meta.get("source_path", "")

        self.logger.info(
            f"解析元数据: city={city}, content_type={content_type}, "
            f"entity_name={entity_name}, source_file={source_file}"
        )

        # ③ 回填到每个 chunk
        for chunk in chunks:
            chunk["city"] = city
            chunk["content_type"] = content_type
            chunk["entity_name"] = entity_name
            chunk["source_file"] = source_file
            chunk["source_path"] = source_path

        # ④ 备份 chunks
        self._backup_chunks(state, chunks)

        # ⑤ 返回状态更新
        return {
            "travel_meta": travel_meta,
            "city": city,
            "content_type": content_type,
            "chunks": chunks,
        }

    def _validate_state(self, state: ImportGraphState):
        """校验输入参数"""
        self.log_step("step1", "参数校验")

        md_content = state.get("md_content")
        if not md_content:
            raise StateFieldError(
                node_name=self.name, field_name="md_content", expected_type=str
            )

        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(
                node_name=self.name, field_name="file_title", expected_type=str
            )

        chunks = state.get("chunks")
        if not chunks or not isinstance(chunks, list):
            raise StateFieldError(
                node_name=self.name, field_name="chunks", expected_type=list
            )

        file_path = state.get("import_file_path") or state.get("md_path") or ""

        return md_content, file_title, chunks, file_path

    def _backup_chunks(self, state, chunks):
        """将回填元数据后的切片备份到 json 文件，供下个节点单元测试使用"""
        local_dir = state.get("file_dir", "")
        if not local_dir:
            return

        os.makedirs(local_dir, exist_ok=True)
        output_path = os.path.join(local_dir, "chunks_travel_meta.json")
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(chunks, f, ensure_ascii=False, indent=4)
            self.logger.info(f"chunks 已备份至: {output_path}")
        except Exception as e:
            self.logger.warning(f"备份失败：{e}")


if __name__ == "__main__":
    setup_logging()

    test_md = """# 三亚景点推荐
## 元数据
- 内容类型：景点介绍
- 城市：三亚
- 景点名称：三亚景点推荐
- 主题：海湾、离岛、西线观光、滨海度假、首次到访

## 目的地概览
三亚是典型的热带滨海度假型目的地...
"""

    test_chunks = [
        {"title": "亚龙湾", "content": "## 亚龙湾\n亚龙湾更适合作为海边停留..."},
        {"title": "蜈支洲岛", "content": "## 蜈支洲岛\n蜈支洲岛更像完整的一日离岛体验..."},
    ]

    state = {
        "md_content": test_md,
        "file_title": "三亚景点推荐",
        "chunks": test_chunks,
        "import_file_path": "data/tourism/景点攻略/三亚景点推荐.md",
        "file_dir": "./temp_test",
    }

    node = TravelMetaExtractNode()
    result = node(state)

    print(json.dumps(result, ensure_ascii=False, indent=2))
