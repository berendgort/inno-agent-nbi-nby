from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, field_validator
from agents.base_models import BaseToolResponse, ReasoningStep, Decision

# Define response models for tools
class ValidationToolResponse(BaseToolResponse):
    is_valid: bool
    message: str

class DeploymentToolResponse(BaseToolResponse):
    success: bool
    service_id: str
    status: str
    message: str

class HealthCheckToolResponse(BaseToolResponse):
    service_id: str
    is_healthy: bool
    status: str
    metrics: Dict[str, Any]
    analysis: str

class DeletionToolResponse(BaseToolResponse):
    success: bool
    service_id: str
    message: str

class MigrationToolResponse(BaseToolResponse):
    success: bool
    service_id: str
    target_node_id: str
    message: str

class ScalingToolResponse(BaseToolResponse):
    success: bool
    service_id: str
    resources: Dict[str, Any]
    message: str

class LowPowerToolResponse(BaseToolResponse):
    success: bool
    node_id: str
    enable_low_power: bool
    message: str

# Define a proper response model for the agent tool selection
class InfraActionResponse(BaseModel):
    """Structured response model for infrastructure action selection"""
    reasoning_steps: List[ReasoningStep]
    decision: Decision
    summary: str
    tool_name: str
    tool_args: Dict[str, Any]
    
    @field_validator('reasoning_steps', mode='before')
    @classmethod
    def handle_null_lists(cls, v):
        """Convert null values to empty lists for robust structured output handling"""
        return v if v is not None else []
    
    @field_validator('tool_args', mode='before')
    @classmethod
    def handle_null_dicts(cls, v):
        """Convert null values to empty dicts for robust structured output handling"""
        return v if v is not None else {}
    
    @field_validator('summary', 'tool_name', mode='before')
    @classmethod
    def handle_null_strings(cls, v):
        """Convert null strings to appropriate defaults"""
        return v if v is not None else "" 