# multi_bot_chat_api/src/core/router.py
from typing import List
from llama_index.core.llms import ChatMessage, LLM

# ไม่มีการ import prompts แล้ว
async def route_query(query: str, chat_history: List[ChatMessage], llm: LLM, routing_prompt_template: str) -> str:
    conversation_history = '\n'.join(
        [f'{m.role.value}: {m.content}' for m in chat_history[-4:]]
    ) if chat_history else 'ไม่มี'

    # ใช้ Prompt Template ที่รับเข้ามาเป็นพารามิเตอร์
    routing_prompt = routing_prompt_template.format(
        conversation_history=conversation_history,
        query=query
    )
    response = await llm.acomplete(routing_prompt)
    decision = response.text.strip().upper()

    # (ส่วน Logic ที่เหลือเหมือนเดิม)
    allowed_decisions = {'RAG', 'FAQ_LINK', 'OUT_OF_SCOPE', 'NEW_TOPIC', 'AMBIGUOUS', 'ABOUT_BOT'}
    if decision not in allowed_decisions:
        return 'OUT_OF_SCOPE'
    return decision