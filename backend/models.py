"""科研辅助智能体的 API 数据模型。

这里仅定义请求与响应结构，不包含业务规则或模型调用逻辑。
"""

from typing import Any, Literal

from pydantic import BaseModel, Field


ResearchRecordType = Literal[
    "progress",
    "attempt",
    "reading",
    "decision",
    "setback",
]

PerspectiveType = Literal["assistant", "auto", "peer", "mentor", "joint"]
DocumentAnalysisType = Literal["structure", "innovation", "core", "comprehensive", "recommendation"]
CoachingMode = Literal["coach", "direct"]
AnalysisDepth = Literal["standard", "deep"]

ResponseMode = Literal[
    "qa",
    "guidance",
    "review",
    "support",
    "safety",
]


class ResearchRecord(BaseModel):
    """一条经过用户确认的科研项目记录。"""

    type: ResearchRecordType
    text: str = Field(min_length=1, max_length=500)
    date: str | None = None


class ChatMessage(BaseModel):
    """用于维持上下文的单条对话消息。"""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class AgentPersona(BaseModel):
    """用户可选的表达偏好；不能改变智能体职责、证据标准或安全边界。"""

    display_name: str = Field(default="", max_length=30)
    address_user_as: str = Field(default="", max_length=30)
    communication_style: Literal["warm", "direct", "socratic", "rigorous"] = "warm"
    description: str = Field(default="", max_length=300)


class ChatRequest(BaseModel):
    """科研问答请求。"""

    message: str = Field(min_length=1, max_length=12000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    records: list[ResearchRecord] = Field(default_factory=list, max_length=50)
    perspective: PerspectiveType = "assistant"
    coaching_mode: CoachingMode = "coach"
    analysis_depth: AnalysisDepth = "standard"
    project_id: int | None = None
    agent_personas: dict[Literal["assistant", "peer", "mentor"], AgentPersona] = Field(default_factory=dict)


class ResearchLoop(BaseModel):
    """把一次问答转化为可执行、可验证的科研闭环。"""

    problem: str
    hypothesis: str
    evidence_gap: str
    next_step: str
    success_criterion: str
    stop_condition: str


class ChatResponse(BaseModel):
    """科研辅助智能体的结构化回答。"""

    mode: ResponseMode
    reply: str
    perspective: str = "同门＋导师"
    verdict: str | None = None
    evidence: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    route: str = "general"
    citations: list[dict[str, str]] = Field(default_factory=list)
    model: str | None = None
    latency_ms: int = 0
    fallback_reason: str | None = None
    agent_name: str = "小研"
    agent_role: str = "科研伙伴"
    agent_state: Literal["calm", "focused", "thinking", "warm", "concerned", "celebrate"] = "calm"
    agent_id: Literal["assistant", "peer", "mentor", "orchestrator"] = "assistant"
    orchestration_mode: Literal["single", "auto", "joint"] = "single"
    participating_agents: list[str] = Field(default_factory=list)
    agent_trace: list[dict[str, Any]] = Field(default_factory=list)
    research_loop: ResearchLoop | None = None
    learning_takeaway: str | None = None
    reflection_question: str | None = None
    suggest_project: bool = False
    retrieval: dict[str, Any] = Field(default_factory=dict)
    expert_module: str = "科研通用分析"
    task_type: str = "general"
    confidence: Literal["高", "中", "低", "待确认"] = "待确认"
    evidence_boundary: list[str] = Field(default_factory=list)
    inferences: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)
    analysis_depth: AnalysisDepth = "standard"
    source: Literal["deepseek", "rules"]


class ProjectInput(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    topic: str = Field(default="", max_length=1000)
    stage: str = Field(default="选题", max_length=50)
    goal: str = Field(default="", max_length=1000)
    method: str = Field(default="", max_length=1000)
    dataset: str = Field(default="", max_length=1000)


class Project(ProjectInput):
    id: int
    created_at: str
    updated_at: str


class RecordInput(BaseModel):
    type: ResearchRecordType
    text: str = Field(min_length=1, max_length=500)
    date: str | None = None


class ProjectGuideRequest(BaseModel):
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    draft: dict[str, str] = Field(default_factory=dict)


class ProjectGuideResponse(BaseModel):
    reply: str
    draft: dict[str, str]
    complete: bool = False
    missing_field: str | None = None
    source: Literal["deepseek", "rules"]


class DocumentAnalysisRequest(BaseModel):
    """针对一篇已导入文献的分析请求。"""

    analysis_type: DocumentAnalysisType = "comprehensive"
    perspective: PerspectiveType = "assistant"
    agent_personas: dict[Literal["assistant", "peer", "mentor"], AgentPersona] = Field(default_factory=dict)


class ProjectInsightRequest(BaseModel):
    """生成项目复盘、导师沟通包或证据链审计。"""

    kind: Literal["weekly_review", "mentor_brief", "evidence_audit"]
    text: str = Field(default="", max_length=12000)
    agent_personas: dict[Literal["assistant", "peer", "mentor"], AgentPersona] = Field(default_factory=dict)


class TaskInput(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    status: Literal["todo", "doing", "blocked", "done"] = "todo"
    success_criterion: str = Field(default="", max_length=500)
    due_date: str | None = None


class ExperimentInput(BaseModel):
    hypothesis: str = Field(min_length=1, max_length=1000)
    change: str = Field(default="", max_length=1000)
    result: str = Field(default="", max_length=1500)
    metric: str = Field(default="", max_length=500)
    conclusion: str = Field(default="", max_length=1000)
    next_step: str = Field(default="", max_length=1000)


class EvidenceClaimInput(BaseModel):
    claim: str = Field(min_length=1, max_length=2000)
    status: Literal["direct", "partial", "unsupported", "unfalsifiable"] = "unsupported"
    evidence: str = Field(default="", max_length=3000)
    gap: str = Field(default="", max_length=1500)
    next_action: str = Field(default="", max_length=1500)


class FeedbackInput(BaseModel):
    rating: Literal["helpful", "unhelpful"]
    response_excerpt: str = Field(min_length=1, max_length=1000)
    note: str = Field(default="", max_length=500)


class TrainingPlanInput(BaseModel):
    goal: str = Field(min_length=2, max_length=500)
    days_per_week: int = Field(default=5, ge=1, le=7)
    minutes_per_day: int = Field(default=45, ge=15, le=240)


class TrainingSubmissionInput(BaseModel):
    content: str = Field(min_length=2, max_length=5000)


class TrainingItemActionInput(BaseModel):
    action: Literal["retry", "skip", "postpone"]

