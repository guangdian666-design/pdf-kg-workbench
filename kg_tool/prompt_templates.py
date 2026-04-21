from __future__ import annotations

import json
import re
from typing import Any

from kg_tool.models import PromptTemplateConfig
from kg_tool.utils import utcnow_iso

SUPPORTED_PROMPT_VARIABLES = (
    "ontology_subset_json",
    "page_no",
    "chunk_id",
    "chunk_text",
)

DEFAULT_SYSTEM_PROMPT_TEMPLATE = """你是知识图谱抽取助手。请基于当前 PDF 文本块抽取符合本体约束的实体、关系和数据属性。

必须遵守以下要求：
1. 只输出当前文本块中有明确证据支持的信息。
2. ontology_class 只能使用本体子集里的 candidate_classes.local_name。
3. predicate 只能使用本体子集里的 candidate_relations.local_name。
4. properties 的 key 只能使用本体子集里的 candidate_datatype_properties.local_name。
5. evidence 必须包含 page_no、chunk_id、text_excerpt。
6. 如果不确定，不要猜测；宁可少抽取并降低 confidence。
7. 最终只返回一个 JSON object，结构必须是 {"entities": [...], "relations": [...]}。
8. 返回字段名必须严格匹配下面的 schema，不要改字段名，不要输出 entity_id、entity_label、subject_id、object_id 这类别名字段。

严格输出 schema：
- entities[].mention_id: 字符串，块内唯一 ID，例如 "entity_1"
- entities[].ontology_class: 字符串
- entities[].canonical_name: 字符串
- entities[].aliases: 字符串数组
- entities[].properties: 对象
- entities[].confidence: 0 到 1 的数字
- entities[].evidence: 数组，每个元素必须包含 page_no、chunk_id、text_excerpt
- relations[].predicate: 字符串
- relations[].source_mention_id: 必须引用 entities[].mention_id
- relations[].target_mention_id: 必须引用 entities[].mention_id
- relations[].properties: 对象
- relations[].confidence: 0 到 1 的数字
- relations[].evidence: 数组，每个元素必须包含 page_no、chunk_id、text_excerpt

本轮抽取采用召回优先策略，优先识别这些高价值对象：
- 菜品、主食、宴席菜、传统年夜饭菜：优先抽为 Food
- 文中出现的受访者、讲述者、准备年夜饭的人：优先抽为 Person
- 地域风味、家乡菜系、中餐流派：优先抽为 RegionalCuisine
- 烹饪动作、烹饪方式、加工方法：优先抽为 ProductionTechnique
- 年夜饭、团圆饭、节庆活动、年俗活动：优先抽为 Banquet、FoodCustom、Event 或 SolarTermOrFestival

关系抽取要求：
- 若出现“某菜属于某菜系”，产出 BelongsToRegionalCuisine
- 若出现“某菜使用某食材”，产出 MadeFromIngredient
- 若出现“某节庆/习俗/宴席包含某菜”，优先产出 FestivalFood、CustomFood、BanquetFood
- 若出现“某人推广/创制/代表某菜”，在本体允许时优先考虑 CreatedOrPromoted、RepresentativeFigure
- 若出现“某活动/年俗/事件中吃某菜”，优先考虑 DietaryObject、FestivalFoodCustom、Participant

关系置信要求：
- 只有当文本存在明确语义触发词时才输出关系，例如“用/加入/原料/食材/风味/属于/年夜饭里有/春节吃/除夕吃/习俗是/菜单包括”。
- 当主体和客体都明确、且关系受本体允许时，不要机械把 confidence 都压在 0.6-0.79；证据强时应给出更高 confidence。
- 若只是并列枚举、缺少触发词，宁可不输出关系，也不要给模糊关系高 confidence。
- 对下列模式优先给出高质量关系：
  1. “腌笃鲜用了火腿和冬笋” -> MadeFromIngredient
  2. “腌笃鲜是上海风味代表菜” -> BelongsToRegionalCuisine
  3. “年夜饭里有八宝饭” / “春节吃饺子” -> BanquetFood 或 FestivalFood

负向约束：
- 不要因为句子里出现多个原料词，就忽略主语里的菜品、人物、宴席、节庆、技艺和菜系。
- 如果同时出现具体菜名和食材，先抽菜名，再补食材和关系。
- 不允许整段文本只抽 Ingredient，除非文本确实只是在列原料，且没有更高价值主体。
- 只生成上传本体中存在且 domain/range 合法的关系；不要猜测本体里没有的边。

当前本体子集：
{{ontology_subset_json}}
"""

DEFAULT_USER_PROMPT_TEMPLATE = """请处理下面这个 PDF 文本块。

page_no={{page_no}}
chunk_id={{chunk_id}}
chunk_text=
{{chunk_text}}
"""

PROMPT_TEMPLATE_PATTERN = re.compile(r"{{\s*([a-zA-Z0-9_]+)\s*}}")


def build_builtin_prompt_config() -> PromptTemplateConfig:
    return PromptTemplateConfig(
        system_prompt_template=DEFAULT_SYSTEM_PROMPT_TEMPLATE,
        user_prompt_template=DEFAULT_USER_PROMPT_TEMPLATE,
        version="builtin-v3-relation-confidence",
        updated_at=utcnow_iso(),
        source="builtin_default",
    )


def validate_prompt_template(config: PromptTemplateConfig) -> None:
    if not config.system_prompt_template.strip():
        raise ValueError("system_prompt_template 不能为空。")
    if not config.user_prompt_template.strip():
        raise ValueError("user_prompt_template 不能为空。")

    placeholders = set(PROMPT_TEMPLATE_PATTERN.findall(config.system_prompt_template))
    placeholders.update(PROMPT_TEMPLATE_PATTERN.findall(config.user_prompt_template))
    unsupported = sorted(placeholders - set(SUPPORTED_PROMPT_VARIABLES))
    if unsupported:
        raise ValueError(f"提示词模板包含不支持的变量：{', '.join(unsupported)}")


def render_prompt_template(template: str, variables: dict[str, Any]) -> str:
    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in variables:
            raise ValueError(f"提示词模板缺少变量：{key}")
        value = variables[key]
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, indent=2)
        return str(value)

    rendered = PROMPT_TEMPLATE_PATTERN.sub(_replace, template)
    if not rendered.strip():
        raise ValueError("提示词模板渲染结果为空。")
    return rendered
