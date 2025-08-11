import os
import asyncio
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union, Callable
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import logging
from dataclasses import dataclass, field

# Configure logger for this module
logger = logging.getLogger("MAESTRO.BaseLLMChat")

# Load environment variables
load_dotenv()

# Common models used across providers
@dataclass
class TokenUsage:
    """Token usage tracking for LLM calls"""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0  # For reasoning models
    
    def add_usage(self, other: 'TokenUsage') -> None:
        """Add another TokenUsage to this one"""
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.reasoning_tokens += other.reasoning_tokens
    
    def to_dict(self) -> Dict[str, int]:
        """Convert to dictionary for serialization"""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "reasoning_tokens": self.reasoning_tokens
        }

class ReasoningStep(BaseModel):
    step: int
    focus: str
    details: str

class Decision(BaseModel):
    selected_option: str
    confidence: float = Field(description="LLM confidence in this step (0.0 to 1.0)")
    key_factor: str

class ReasoningResponse(BaseModel):
    reasoning_steps: List[ReasoningStep]
    decision: Decision
    summary: str

class BaseLLMChat(ABC):
    """
    Abstract base class for LLM chat providers with common interface.
    
    SEED TRACKING:
        All LLM API calls automatically include MAESTRO_RUN_SEED for traceability.
        This ensures reproducible experiments and consistent logging across all providers.
        
    INTERNAL METHODS (DO NOT USE DIRECTLY):
        - __init__
        - set_system_message
        - add_to_memory
        - get_memory
        - clear_memory
        - _create_span
        - _end_span
        - _get_maestro_seed (for internal seed tracking)
    
    PUBLIC METHODS (SAFE FOR AGENTS TO USE):
        - tool_use_with_reasoning: Complete tool execution cycle with memory
        - react_json_reasoning: Generate JSON with ReAct reasoning
    """
    
    def __init__(self):
        """Initialize base chat provider with token tracking"""
        self.total_token_usage = TokenUsage()
    
    def get_token_usage(self) -> TokenUsage:
        """Get total token usage across all calls"""
        return self.total_token_usage
    
    def reset_token_usage(self) -> None:
        """Reset token usage tracking"""
        self.total_token_usage = TokenUsage()
    
    def _get_maestro_seed(self) -> Optional[str]:
        """
        INTERNAL METHOD - Get the current MAESTRO_RUN_SEED for traceability.
        
        Returns:
            The current seed value or None if not set
        """
        return os.getenv("MAESTRO_RUN_SEED")
    
    def _log_seed_usage(self, operation: str) -> None:
        """
        INTERNAL METHOD - Log seed usage for an LLM operation.
        
        Args:
            operation: Description of the operation (e.g., "reasoning", "tool_use")
        """
        maestro_seed = self._get_maestro_seed()
        agent_name = getattr(self, 'agent_name', 'unknown_agent')
        
        if maestro_seed:
            logging.info(f"🎲 {agent_name}: {operation} with MAESTRO_RUN_SEED={maestro_seed}")
        else:
            logging.debug(f"🎲 {agent_name}: {operation} with no seed set")
    
    @abstractmethod
    def set_system_message(self, content: str) -> None:
        """Set the system message for agent instructions."""
        pass
        
    @abstractmethod
    def add_to_memory(self, role: str, content: Union[str, Dict[str, Any]]) -> None:
        """Add a message to memory and trim if needed."""
        pass
            
    @abstractmethod
    def get_memory(self) -> List[Dict[str, Any]]:
        """Get current conversation memory including system message."""
        pass
    
    @abstractmethod
    def clear_memory(self) -> None:
        """Reset the conversation memory."""
        pass
    
    @abstractmethod
    def tool_use_with_reasoning(
        self,
        user_message: str,
        tools: List[Dict[str, Any]],
        available_functions: Dict[str, Callable],
        tool_choice: Union[str, Dict[str, Any]] = "auto",
        store_in_memory: bool = True,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_completion_tokens: Optional[int] = None,
        tool_invocation_context: Optional[Any] = None,
        reasoning_format: Optional[str] = None,  # New for reasoning models
        reasoning_effort: Optional[str] = None   # New for reasoning models
    ) -> str:
        """
        Complete tool use execution cycle with reasoning and memory management.
        
        Note: All API calls automatically include MAESTRO_RUN_SEED for traceability.
        """
        pass

    @abstractmethod
    def react_json_reasoning(
        self,
        messages: List[Dict[str, Any]],
        response_model: Any = ReasoningResponse,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_completion_tokens: Optional[int] = None,
        reasoning_format: Optional[str] = None,  # New for reasoning models
        reasoning_effort: Optional[str] = None   # New for reasoning models
    ) -> Any:
        """
        Generate structured JSON with explicit reasoning steps (ReAct style).
        
        Note: All API calls automatically include MAESTRO_RUN_SEED for traceability.
        """
        pass

    @abstractmethod
    def get_available_models(self) -> Dict[str, Dict[str, str]]:
        """
        Get available models for this provider.
        
        Returns:
            Dictionary of available models with metadata including:
            - provider: The provider name
            - model_id: The actual model identifier used for API calls
            - description: Human-readable description of the model
        """
        pass

def get_chat_provider(
    provider: str = "openrouter",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.5,
    max_completion_tokens: int = 10000,
    memory_size: int = 10,
    agent_name: str = "unnamed_agent",
    **kwargs
) -> BaseLLMChat:
    """
    Factory function to create an LLM chat provider based on the specified provider name.
    
    Args:
        provider: The LLM provider to use ('groq', 'fireworks')
        api_key: API key for the provider (optional, will check env vars if not provided)
        model: Model name to use (provider-specific defaults will be used if not specified)
        temperature: Sampling temperature (0.0 to 1.0)
        max_completion_tokens: Maximum number of tokens in completion
        memory_size: Number of conversation turns to keep in memory
        agent_name: Name for the agent
        **kwargs: Additional provider-specific parameters
        
    Returns:
        An instance of the specified LLM chat provider
        
    Raises:
        ValueError: If an unsupported provider is specified
    """
    if provider.lower() == "groq":
        from .old_providers.groq_chat import GroqChat
        
        # Use provider-specific default model if not specified
        default_model = model or "meta-llama/llama-4-scout-17b-16e-instruct"
        
        return GroqChat(
            api_key=api_key,
            model=default_model,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            memory_size=memory_size,
            agent_name=agent_name,
            **kwargs
        )
    
    elif provider.lower() == "fireworks":
        from .old_providers.fireworks_chat import FireworksChat
        
        # Use provider-specific default model if not specified
        default_model = model or "accounts/fireworks/models/deepseek-r1-0528"
        
        return FireworksChat(
            api_key=api_key,
            model=default_model,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            memory_size=memory_size,
            agent_name=agent_name,
            **kwargs
        )
    
    elif provider.lower() == "openrouter":
        from .openrouter_chat import OpenRouterChat
        
        # Use provider-specific default model if not specified
        default_model = model or "qwen/qwen3-235b-a22b"
        
        return OpenRouterChat(
            api_key=api_key,
            model=default_model,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            memory_size=memory_size,
            agent_name=agent_name,
            **kwargs
        )
    
    else:
        raise ValueError(f"Unsupported provider: {provider}. Use 'groq', 'fireworks', or 'openrouter'.")

def get_all_available_models() -> Dict[str, Dict[str, Dict[str, str]]]:
    """
    Get all available models across all providers.
    
    Returns:
        Dictionary organized by provider, then by model name, with model metadata
        
    Example:
        {
            "groq": {
                "llama4-scout-17b": {
                    "provider": "groq",
                    "model_id": "meta-llama/llama-4-scout-17b-16e-instruct", 
                    "description": "Instruction-tuned, balanced reasoning"
                }
            },
            "fireworks": {
                "deepseek-r1": {
                    "provider": "fireworks",
                    "model_id": "accounts/fireworks/models/deepseek-r1-0528",
                    "description": "Advanced reasoning model with <think> tags support"
                }
            }
        }
    """
    all_models = {}
    
    # Get models from each provider
    providers = ["groq", "fireworks", "openrouter"]
    
    for provider_name in providers:
        try:
            provider = get_chat_provider(provider_name)
            all_models[provider_name] = provider.get_available_models()
        except Exception as e:
            # Skip providers that might not be available (missing API keys, etc.)
            logger.warning(f"Could not get models for {provider_name}: {e}")
            continue
    
    return all_models
