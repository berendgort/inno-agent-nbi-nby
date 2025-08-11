# This module defines standardized models for agent responses in the MAESTRO system.
# The goal is to ensure consistent, explainable, and transparent reasoning across 
# all agents in the orchestration pipeline.
#
# These models support the core agent design philosophy:
# 1. Structured reasoning - Forces agents to use step-by-step reasoning
# 2. Transparent decision flow - Makes reasoning and decision process explainable
# 3. Type safety - Uses Pydantic for validation and consistency
# 4. Graceful degradation - Supports consistent error responses
# 5. Consistency - Ensures all agents follow the same response pattern
#
# When all agents return results using these models, the MAESTRO orchestrator
# can aggregate the reasoning from each agent, providing a comprehensive
# explanation of the entire workflow for better explainability and debugging.
# This helps operators understand exactly how decisions were made at each step.

# # ... after your main intent analysis logic ...
# from time import time

# # Assume you have:
# # - reasoning_steps: List[ReasoningStep]
# # - decision: Decision
# # - summary: str
# # - response: Dict[str, Any] (the original output)
# # - status: str

# processing_time = time() - start_time
# confidence = getattr(decision, "llm_confidence", response.get("llm_confidence", 0.0))

# agent_result = AgentResult(
#     status=status,
#     summary=summary,
#     reasoning_steps=reasoning_steps,
#     decision=decision,
#     quantitative_metrics={
#         "llm_confidence": confidence,
#         "processing_time": processing_time,
#         "timestamp": time(),
#         "request_id": request_id,
#         "reasoning_effort": {
#             "total_reasoning_tokens": llm_client.get_token_usage().reasoning_tokens,
#             "total_tokens": llm_client.get_token_usage().total_tokens,
#             "prompt_tokens": llm_client.get_token_usage().prompt_tokens,
#             "completion_tokens": llm_client.get_token_usage().completion_tokens
#         }
#     },
#     agent_name="intent",
#     output=response
# )
# return agent_result.model_dump()

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Literal

# Temperature settings for reasoning tasks across all agents
# These constants ensure consistent temperature usage throughout the system
class ReasoningTemperature:
    """Standard temperature settings for LLM reasoning tasks."""
    ULTRA_DETERMINISTIC = 0.01  # For critical fixes requiring exact behavior
    HIGHLY_DETERMINISTIC = 0.05  # For validation and error recovery
    MODERATELY_DETERMINISTIC = 0.1  # For analysis and evaluation
    BALANCED = 0.15  # For critique needing both consistency and flexibility
    EXPLORATORY = 0.2  # For early planning iterations

class ReasoningStep(BaseModel):
    """A single step in an agent's reasoning process. Used to capture the
    step-by-step decision making that leads to the final recommendation."""
    step: int  # The sequence number of this reasoning step
    focus: str  # What aspect of the problem this step examines
    details: str  # The actual reasoning and analysis done in this step

class ReasoningEffort(BaseModel):
    """Tracks the reasoning effort (token usage) for an agent."""
    total_reasoning_tokens: int = Field(default=0, description="Total reasoning tokens used by the agent")
    total_tokens: int = Field(default=0, description="Total tokens (prompt + completion + reasoning) used by the agent")
    prompt_tokens: int = Field(default=0, description="Prompt tokens used by the agent")
    completion_tokens: int = Field(default=0, description="Completion tokens used by the agent")

class Decision(BaseModel):
    """The final decision produced by an agent, including LLM confidence and rationale."""
    selected_option: str  # The chosen option or action
    llm_confidence: Optional[float] = Field(default=None)  # Optional LLM confidence level (0.0 to 1.0)
    key_factor: str  # The primary factor that drove this decision

class BaseToolResponse(BaseModel):
    """Base response model for all tool operations"""
    reasoning_steps: List[ReasoningStep]
    decision: Decision
    summary: str

class AgentResult(BaseModel):
    """The standardized result structure that every agent in MAESTRO returns.
    This ensures consistent response formats for aggregation and display."""
    status: str  # Success, error, etc.
    summary: str  # Human-readable summary of the agent's conclusion
    reasoning_steps: List[ReasoningStep]  # The step-by-step reasoning process
    decision: Decision  # The final decision details
    quantitative_metrics: Dict[str, Any] = Field(default_factory=dict)  # Numerical metrics (time, llm_confidence, etc.)
    reasoning_effort: Optional[ReasoningEffort] = Field(default=None, description="Token usage and reasoning effort tracking")
    agent_name: str  # Which agent produced this result
    output: Optional[Dict[str, Any]] = None  # Agent-specific output (placement, deployment details, etc.)


# Define orchestration models
class OrchestrationStep(BaseModel):
    """Represents a single step in an orchestration plan"""
    step_number: int = Field(description="The sequence number of this step")
    action: str = Field(description="The action to perform (deploy, migrate, scale, etc.)")
    service_id: Optional[str] = Field(None, description="The ID of the service this step affects")
    source_node: Optional[str] = Field(None, description="Source node for migrations")
    target_node: Optional[str] = Field(None, description="Target node for the action")
    resources: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Resource requirements")
    node_id: Optional[str] = Field(None, description="Node ID for low-power operations")
    enable_low_power: Optional[bool] = Field(None, description="Whether to enable low-power mode")
    dependencies: List[int] = Field(default_factory=list, description="Steps that must complete before this one")
    reasoning: str = Field(description="Why this step is necessary")
    completed: bool = Field(default=False, description="Whether this step has been completed")
    result: Optional[Dict[str, Any]] = Field(None, description="The result of executing this step")
    confidence: float = Field(description="LLM confidence in this step (0.0 to 1.0)")

class OrchestrationPlan(BaseModel):
    """A complete orchestration plan with multiple steps"""
    plan_id: str = Field(description="Unique identifier for this plan")
    plan_type: str = Field(description="Type of plan (deployment, migration, scaling, etc.)")
    steps: List[OrchestrationStep] = Field(description="Ordered list of steps to execute")
    current_step_index: int = Field(default=0, description="Index of the current step being executed")
    reasoning_steps: List[ReasoningStep] = Field(default_factory=list)
    decision: Decision
    summary: str
    is_composite: bool = Field(default=False, description="Whether this plan represents a composite intent")
    combined_intent_types: List[str] = Field(default_factory=list, description="List of intent types when this is a composite intent")