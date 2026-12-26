"""LangChain 编排与流式呈现。

只流式输出可展示的工作状态和最终回答，不转发模型的 reasoning_content，
避免把隐藏推理误当成可验证结论。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, TypedDict

from backend.models import ChatRequest, ChatResponse

try:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_core.runnables import RunnableLambda
    from langchain_openai import ChatOpenAI

    LANGCHAIN_AVAILABLE = True
except ImportError:  # 安装依赖前仍允许旧版非流式接口启动
    LANGCHAIN_AVAILABLE = False


class ChatFlowState(TypedDict, total=False):
    request: ChatRequest
    route_label: str
    prepared: ChatResponse


def build_chat_chain():
    """构建轻量 Runnable 工作流；耗时模型调用保持异步。"""
    if not LANGCHAIN_AVAILABLE:
        return None

    def route_node(state: ChatFlowState) -> ChatFlowState:
        req = state["request"]
        label = "三个智能体协作" if req.perspective == "joint" else "单智能体专业处理"
        return {**state,"route_label":label}

    def ready_node(state: ChatFlowState) -> ChatFlowState:
        return state

    return RunnableLambda(route_node) | RunnableLambda(ready_node)


async def run_chat_chain(
    request: ChatRequest,
    prepare: Callable[[ChatRequest], Awaitable[ChatResponse]],
) -> AsyncIterator[tuple[str, Any]]:
    """输出工作流阶段，缺少 LangChain 时保持等价降级。"""
    chain = build_chat_chain()
    if chain is None:
        route_label = "兼容模式"
    else:
        result=chain.invoke({"request":request})
        route_label=result["route_label"]
    yield "route", {"route_label":route_label}

    # 耗时模型调用期间定期产生活跃事件，避免 SSE 被当成空闲连接关闭。
    task=asyncio.create_task(prepare(request))
    try:
        while not task.done():
            done,_=await asyncio.wait({task},timeout=10)
            if not done:
                yield "heartbeat", {"message":"仍在分析材料与整合回答"}
        yield "prepare", {"prepared":task.result()}
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


async def stream_presented_answer(
    prepared: ChatResponse,
    request: ChatRequest,
    *,
    api_key: str,
    base_url: str,
    model_name: str,
) -> AsyncIterator[str]:
    """将已审查的结构化结果流式呈现；模型不可用时一次性返回原回答。"""
    if not LANGCHAIN_AVAILABLE or not api_key or prepared.source != "deepseek":
        yield prepared.reply
        return

    system = """你是科研助手的最终呈现层。请把给定的已审查回答整理成自然、清晰的中文 Markdown。
不得添加输入中不存在的新事实、论文、实验结果或共识；不得删除关键证据边界、风险和条件；不得输出 JSON；不得描述或展示隐藏推理过程。直接输出面向学生的正式回答。"""
    payload = {
        "user_question": request.message,
        "agent_name": prepared.agent_name,
        "prepared_reply": prepared.reply,
        "verdict": prepared.verdict,
        "evidence_boundary": prepared.evidence_boundary,
        "inferences": prepared.inferences,
        "assumptions": prepared.assumptions,
        "evidence_gaps": prepared.evidence_gaps,
    }
    model = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url.rstrip("/"),
        temperature=0.1,
        streaming=True,
        timeout=75,
        max_retries=1,
    )
    async for chunk in model.astream(
        [SystemMessage(content=system), HumanMessage(content=json.dumps(payload, ensure_ascii=False))]
    ):
        # DeepSeek 的 reasoning_content 不在 content 中，因此不会被转发。
        content = chunk.content
        if isinstance(content, str) and content:
            yield content

