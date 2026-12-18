def build_context_augmentation_prompt(documentation_summary: str) -> str:
    return f"""
Given a database and its structured documentation summary:
{documentation_summary}

Please generate 5 alternative descriptions of the database summary, table, columns and relationship explanations using different natural language expressions.

Rules:
- Keep table names the same.
- Keep column names the same.
- Keep the sample values the same.
- Keep the same structure.
- Do not use markdown.
- The output must be plain text.

Return your answer as:
[Variant 1]
<description>
[Variant 2]
<description>
...
[Variant 5]
<description>
""".strip()


def build_entity_augmentation_prompt(documentation_summary: str) -> str:
    return f"""
Given a database and its structured documentation summary:
{documentation_summary}

Please generate 5 alternative versions of the documentation by modifying the names of the tables and columns to equivalent alternatives (e.g., synonyms, abbreviations, or realistic name substitutions), while keeping the meaning and structure the same.

Rules:
- Sample values must stay the same.
- Relationships must remain logically consistent.
- Structure and order must stay the same.
- Do not use markdown.
- The output must be plain text.

Return your answer as:
[Variant 1]
<description>
[Variant 2]
<description>
...
[Variant 5]
<description>
""".strip()