"""
OpenRouter Model Cards - Comprehensive model definitions and capabilities.

This module provides structured model information for OpenRouter API integration,
including pricing, capabilities, and provider-specific configurations.
"""

from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
from enum import Enum


class ModelProvider(str, Enum):
    """Supported model providers via OpenRouter"""
    GROQ = "Groq"
    CEREBRAS = "Cerebras"


class ModelCapability(str, Enum):
    """Model capabilities and features"""
    STRUCTURED_OUTPUTS = "structured_outputs"
    TOOL_CALLING = "tool_calling"
    REASONING = "reasoning"
    FUNCTION_CALLING = "function_calling"
    JSON_MODE = "json_mode"
    IMAGE_INPUT = "image_input"
    WEB_SEARCH = "web_search"
    LONG_CONTEXT = "long_context"
    MULTILINGUAL = "multilingual"
    CODE_GENERATION = "code_generation"
    FAST_INFERENCE = "fast_inference"
    CREATIVE_WRITING = "creative_writing"


class InstructorMode(str, Enum):
    """Instructor modes for OpenRouter integration"""
    JSON_MODE = "JSON_MODE"
    TOOLS = "TOOLS"


@dataclass
class InstructorConfig:
    """Instructor-specific configuration for structured outputs"""
    mode: InstructorMode
    max_retries: int = 5
    supports_streaming: bool = False
    supports_partial_streaming: bool = False
    supports_iterable: bool = False
    additional_kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelPricing:
    """Model pricing information"""
    input_tokens_per_million: float  # Cost per million input tokens
    output_tokens_per_million: float  # Cost per million output tokens
    image_tokens_per_million: float = 0.0  # Cost per million image tokens
    request_cost: float = 0.0  # Cost per request
    web_search_cost: float = 0.0  # Cost per web search
    reasoning_tokens_per_million: float = 0.0  # Cost per million reasoning tokens
    
    def format_pricing(self) -> str:
        """Format pricing for display"""
        return f"${self.input_tokens_per_million:.3f}/M input, ${self.output_tokens_per_million:.3f}/M output"


@dataclass
class ModelLimits:
    """Model context and token limits"""
    context_length: int  # Maximum context window
    max_completion_tokens: int  # Maximum output tokens
    max_requests_per_minute: Optional[int] = None
    max_tokens_per_minute: Optional[int] = None


@dataclass
class ModelCard:
    """Complete model information card"""
    
    # Basic identification
    model_id: str  # OpenRouter model ID
    name: str  # Human-readable name
    provider: ModelProvider  # Primary provider
    family: str  # Model family (e.g., "Qwen", "Kimi")
    
    # Technical specifications
    parameters: Optional[str] = None  # Parameter count description
    architecture: Optional[str] = None  # Model architecture type
    created_date: Optional[str] = None  # Model creation date
    
    # Capabilities and features
    capabilities: List[ModelCapability] = field(default_factory=list)
    supported_languages: List[str] = field(default_factory=lambda: ["English"])
    
    # Pricing and limits
    pricing: Optional[ModelPricing] = None
    limits: Optional[ModelLimits] = None
    
    # Provider-specific settings
    recommended_providers: List[ModelProvider] = field(default_factory=list)
    fallback_providers: List[ModelProvider] = field(default_factory=list)
    
    # Instructor configuration for structured outputs
    instructor_config: Optional[InstructorConfig] = None
    
    # Usage recommendations
    description: str = ""
    use_cases: List[str] = field(default_factory=list)
    performance_notes: List[str] = field(default_factory=list)
    
    # Configuration hints
    recommended_temperature: float = 0.7
    recommended_max_tokens: int = 40000
    supports_system_messages: bool = True
    
    def __post_init__(self):
        """Validate model card after initialization"""
        if not self.model_id:
            raise ValueError("model_id is required")
        if not self.name:
            raise ValueError("name is required")
        if self.recommended_providers and self.provider not in self.recommended_providers:
            self.recommended_providers.insert(0, self.provider)
        
        # Set default instructor config if not provided - using provider-specific modes for OpenRouter
        if not self.instructor_config and self.supports_structured_outputs:
            # Use JSON mode for providers that don't support complex JSON schemas
            if self.provider == ModelProvider.CEREBRAS:
                self.instructor_config = InstructorConfig(
                    mode=InstructorMode.JSON_MODE,
                    max_retries=10,
                    supports_streaming=True,
                    supports_partial_streaming=True
                )
            else:
                # Other providers can use standard tools mode
                self.instructor_config = InstructorConfig(
                    mode=InstructorMode.TOOLS,
                    max_retries=10,
                    supports_streaming=True,
                    supports_partial_streaming=True
                )
    
    @property
    def is_reasoning_model(self) -> bool:
        """Check if model supports advanced reasoning"""
        return ModelCapability.REASONING in self.capabilities
    
    @property
    def supports_structured_outputs(self) -> bool:
        """Check if model supports structured JSON outputs"""
        return ModelCapability.STRUCTURED_OUTPUTS in self.capabilities
    
    @property
    def supports_tools(self) -> bool:
        """Check if model supports tool/function calling"""
        return (ModelCapability.TOOL_CALLING in self.capabilities or
                ModelCapability.FUNCTION_CALLING in self.capabilities)
    
    def get_openrouter_config(self) -> Dict[str, Any]:
        """Get configuration for OpenRouter API"""
        config = {
            "model": self.model_id,
            "provider": {"only": [self.provider.value]}
        }
        
        if self.limits:
            if self.limits.max_completion_tokens:
                config["max_tokens"] = self.limits.max_completion_tokens
                
        return config


# =============================================================================
# MODEL DEFINITIONS
# =============================================================================

# Kimi K2 Model
KIMI_K2 = ModelCard(
    model_id="moonshotai/kimi-k2",
    name="Kimi K2",
    provider=ModelProvider.GROQ,
    family="Kimi",
    parameters="1T total (32B active via MoE)",
    architecture="Mixture of Experts (MoE)",
    created_date="2025-07-11",
    
    capabilities=[
        ModelCapability.LONG_CONTEXT,
        ModelCapability.MULTILINGUAL,
        ModelCapability.CODE_GENERATION,
        ModelCapability.CREATIVE_WRITING,
        ModelCapability.STRUCTURED_OUTPUTS,
        ModelCapability.TOOL_CALLING
    ],
    
    supported_languages=[
        "English", "Chinese", "Japanese", "Korean", "French", "German", 
        "Spanish", "Italian", "Portuguese", "Russian"
    ],
    
    pricing=ModelPricing(
        input_tokens_per_million=0.14,
        output_tokens_per_million=2.49
    ),
    
    limits=ModelLimits(
        context_length=128000,
        max_completion_tokens=40000,
        max_requests_per_minute=100,
        max_tokens_per_minute=50000
    ),
    
    recommended_providers=[ModelProvider.GROQ],
    fallback_providers=[],
    
    instructor_config=InstructorConfig(
        mode=InstructorMode.JSON_MODE,  # Kimi K2 requires JSON mode for compatibility with Groq
        max_retries=10,
        supports_streaming=False,
        supports_partial_streaming=False,
        supports_iterable=True
    ),
    
    description=(
        "Kimi K2 is a state-of-the-art Mixture-of-Experts (MoE) language model with 1 trillion "
        "total parameters and 32 billion activated per forward pass. Optimized for agentic "
        "capabilities including advanced tool use and code synthesis. Excels across "
        "coding and tool-use benchmarks with long-context support up to 128K tokens."
    ),
    
    use_cases=[
        "Long document analysis and summarization",
        "Complex code generation and debugging", 
        "Agentic tool use and automation",
        "Multi-step problem solving tasks",
        "Creative writing with long context",
        "Technical documentation generation"
    ],
    
    performance_notes=[
        "Excellent performance on coding benchmarks (LiveCodeBench, SWE-bench)",
        "Strong performance on problem-solving tasks (ZebraLogic, GPQA)",
        "Advanced tool-use performance (Tau2, AceBench)",
        "Long context handling up to 128K tokens",
        "Fast inference with MoE architecture efficiency",
        "Competitive pricing for output tokens"
    ],
    
    recommended_temperature=0.7,
    recommended_max_tokens=40000,
    supports_system_messages=True
)

# Qwen3 235B A22B Model
QWEN3_235B = ModelCard(
    model_id="qwen/qwen3-235b-a22b",
    name="Qwen3 235B A22B",
    provider=ModelProvider.CEREBRAS,
    family="Qwen3",
    parameters="235B total (22B active via MoE)",
    architecture="Mixture of Experts (MoE)",
    created_date="2025-04-28",
    
    capabilities=[
        ModelCapability.REASONING,
        ModelCapability.STRUCTURED_OUTPUTS,
        ModelCapability.TOOL_CALLING,
        ModelCapability.FUNCTION_CALLING,
        ModelCapability.JSON_MODE,
        ModelCapability.LONG_CONTEXT,
        ModelCapability.MULTILINGUAL,
        ModelCapability.CODE_GENERATION,
        ModelCapability.FAST_INFERENCE,
        ModelCapability.CREATIVE_WRITING,
        ModelCapability.WEB_SEARCH
    ],
    
    supported_languages=[
        "English", "Chinese", "Japanese", "Korean", "French", "German", 
        "Spanish", "Italian", "Portuguese", "Russian", "Arabic", "Hindi",
        "Thai", "Vietnamese", "Indonesian", "Malay", "Turkish", "Dutch",
        "Swedish", "Norwegian", "Danish", "Finnish", "Polish", "Czech"
    ],
    
    pricing=ModelPricing(
        input_tokens_per_million=0.13,
        output_tokens_per_million=0.60
    ),
    
    limits=ModelLimits(
        context_length=128000,  # Native 128K, extendable to ~131K
        max_completion_tokens=40000,
        max_requests_per_minute=60,
        max_tokens_per_minute=100000
    ),
    
    recommended_providers=[ModelProvider.CEREBRAS],
    fallback_providers=[],  # NO FALLBACKS - CRASH IF CEREBRAS NOT AVAILABLE
    
    instructor_config=InstructorConfig(
        mode=InstructorMode.JSON_MODE,  # Use JSON mode - Cerebras doesn't support min/max constraints in TOOLS mode
        max_retries=10,
        supports_streaming=True,
        supports_partial_streaming=True,
        supports_iterable=True
    ),
    
    description=(
        "Qwen3 235B A22B is a cutting-edge Mixture of Experts model with 235B total parameters "
        "and 22B active parameters. This model offers exceptional performance across "
        "reasoning, coding, multilingual tasks, and creative writing. Features dual-mode operation "
        "with 'thinking' mode for complex reasoning and 'non-thinking' mode for efficient dialogue."
    ),
    
    use_cases=[
        "Advanced mathematical reasoning and problem solving",
        "Complex code generation, debugging, and optimization",
        "Multilingual translation (119+ languages)",
        "Long document analysis and processing",
        "Creative writing and content generation",
        "Agent tool use and function calling",
        "Structured data extraction and JSON generation",
        "Educational content creation and tutoring",
        "Research assistance and analysis",
        "Technical documentation and API design"
    ],
    
    performance_notes=[
        "State-of-the-art reasoning capabilities with dual thinking modes",
        "Excellent long context handling up to 128K tokens",
        "Best-in-class code generation and debugging",
        "Superior multilingual performance across 119+ languages",
        "Optimized for both complex reasoning and fast dialogue",
        "Excellent tool calling and structured output support",
        "Fast inference via Cerebras provider",
        "Strong performance on mathematical and logical tasks"
    ],
    
    recommended_temperature=0.5,  # Lower for better reasoning
    recommended_max_tokens=40000,
    supports_system_messages=True
)

# DeepSeek R1 Distill Llama 70B Model
DEEPSEEK_R1_DISTILL_LLAMA_70B = ModelCard(
    model_id="deepseek/deepseek-r1-distill-llama-70b",
    name="DeepSeek R1 Distill Llama 70B",
    provider=ModelProvider.CEREBRAS,
    family="DeepSeek",
    parameters="70B",
    architecture="Transformer",
    created_date="2025-01-23",
    
    capabilities=[
        ModelCapability.REASONING,
        ModelCapability.STRUCTURED_OUTPUTS,
        ModelCapability.TOOL_CALLING,
        ModelCapability.FUNCTION_CALLING,
        ModelCapability.JSON_MODE,
        ModelCapability.LONG_CONTEXT,
        ModelCapability.MULTILINGUAL,
        ModelCapability.CODE_GENERATION,
        ModelCapability.FAST_INFERENCE,
        ModelCapability.CREATIVE_WRITING
    ],
    
    supported_languages=[
        "English", "Chinese", "Japanese", "Korean", "French", "German", 
        "Spanish", "Italian", "Portuguese", "Russian", "Arabic", "Hindi"
    ],
    
    pricing=ModelPricing(
        input_tokens_per_million=0.05,
        output_tokens_per_million=0.05
    ),
    
    limits=ModelLimits(
        context_length=131072,  # 131K tokens
        max_completion_tokens=40000,
        max_requests_per_minute=100,
        max_tokens_per_minute=100000
    ),
    
    recommended_providers=[ModelProvider.CEREBRAS],
    fallback_providers=[],
    
    instructor_config=InstructorConfig(
        mode=InstructorMode.JSON_MODE,  # Use JSON mode - Cerebras doesn't support complex schemas
        max_retries=10,
        supports_streaming=True,
        supports_partial_streaming=True,
        supports_iterable=True
    ),
    
    description=(
        "DeepSeek R1 Distill Llama 70B is a distilled large language model based on "
        "Llama-3.3-70B-Instruct, using outputs from DeepSeek R1. The model combines advanced "
        "distillation techniques to achieve high performance across multiple benchmarks while "
        "maintaining competitive performance comparable to larger frontier models."
    ),
    
    use_cases=[
        "Advanced mathematical reasoning and problem solving",
        "Competitive programming and algorithmic challenges",
        "Complex code generation and optimization",
        "Mathematical proof generation and verification",
        "Educational content creation and tutoring",
        "Research assistance and analysis",
        "Long document processing and analysis",
        "Multi-step logical reasoning tasks",
        "Technical writing and documentation",
        "Data analysis and interpretation"
    ],
    
    performance_notes=[
        "AIME 2024 pass@1: 70.0% - Strong mathematical reasoning",
        "MATH-500 pass@1: 94.5% - Excellent mathematical problem solving",
        "CodeForces Rating: 1633 - Competitive programming capability",
        "Distilled from DeepSeek R1 for efficient performance",
        "Based on Llama-3.3-70B-Instruct architecture",
        "Long context support up to 131K tokens",
        "Competitive performance vs larger frontier models",
        "Excellent price-performance ratio",
        "Fast inference via Cerebras provider"
    ],
    
    recommended_temperature=0.3,  # Lower for better reasoning accuracy
    recommended_max_tokens=40000,
    supports_system_messages=True
)

# Meta Llama 4 Scout Model
LLAMA_4_SCOUT = ModelCard(
    model_id="meta-llama/llama-4-scout",
    name="Llama 4 Scout",
    provider=ModelProvider.CEREBRAS,
    family="Llama",
    parameters="109B total (17B active via MoE)",
    architecture="Mixture of Experts (MoE)",
    created_date="2025-04-05",
    
    capabilities=[
        ModelCapability.REASONING,
        ModelCapability.STRUCTURED_OUTPUTS,
        ModelCapability.TOOL_CALLING,
        ModelCapability.FUNCTION_CALLING,
        ModelCapability.JSON_MODE,
        ModelCapability.LONG_CONTEXT,
        ModelCapability.MULTILINGUAL,
        ModelCapability.CODE_GENERATION,
        ModelCapability.FAST_INFERENCE,
        ModelCapability.CREATIVE_WRITING,
        ModelCapability.IMAGE_INPUT
    ],
    
    supported_languages=[
        "English", "Spanish", "French", "German", "Italian", "Portuguese", 
        "Hindi", "Thai", "Chinese", "Japanese", "Korean", "Arabic"
    ],
    
    pricing=ModelPricing(
        input_tokens_per_million=0.08,
        output_tokens_per_million=0.30
    ),
    
    limits=ModelLimits(
        context_length=1048576,  # 1M+ tokens
        max_completion_tokens=40000,
        max_requests_per_minute=100,
        max_tokens_per_minute=200000
    ),
    
    recommended_providers=[ModelProvider.CEREBRAS],
    fallback_providers=[ModelProvider.GROQ],
    
    instructor_config=InstructorConfig(
        mode=InstructorMode.JSON_MODE,  # Use JSON mode - Cerebras doesn't support complex schemas
        max_retries=10,
        supports_streaming=True,
        supports_partial_streaming=True,
        supports_iterable=True
    ),
    
    description=(
        "Llama 4 Scout 17B Instruct is a mixture-of-experts (MoE) language model developed by Meta, "
        "activating 17 billion parameters out of a total of 109B. It supports native multimodal input "
        "(text and image) and multilingual output across 12 supported languages. Designed for "
        "assistant-style interaction and visual reasoning, Scout uses 16 experts per forward pass and "
        "features an impressive context length of over 1 million tokens."
    ),
    
    use_cases=[
        "Multimodal analysis combining text and images",
        "Long document processing and analysis",
        "Visual reasoning and image understanding",
        "Multilingual chat and conversation",
        "Image captioning and description",
        "Complex code generation with visual context",
        "Educational content with visual components",
        "Research assistance with document images",
        "Technical documentation with diagrams",
        "Creative writing with visual inspiration"
    ],
    
    performance_notes=[
        "Native multimodal support for text and image input",
        "Massive 1M+ token context window for extensive documents",
        "16 experts per forward pass with MoE efficiency",
        "Trained on ~40 trillion tokens for comprehensive knowledge",
        "Early fusion architecture for seamless modality integration",
        "Optimized for assistant-style interactions",
        "Strong visual reasoning capabilities",
        "Support for 12 languages with multilingual output",
        "Training data up to August 2024",
        "Released under Llama 4 Community License"
    ],
    
    recommended_temperature=0.7,
    recommended_max_tokens=40000,
    supports_system_messages=True
)




# =============================================================================
# MODEL REGISTRY
# =============================================================================

MODEL_REGISTRY: Dict[str, ModelCard] = {
    # Kimi Models
    "moonshotai/kimi-k2": KIMI_K2,
    
    # Qwen3 Models  
    "qwen/qwen3-235b-a22b": QWEN3_235B,
    
    # DeepSeek Models
    "deepseek/deepseek-r1-distill-llama-70b": DEEPSEEK_R1_DISTILL_LLAMA_70B,
    
    # Meta Llama Models
    "meta-llama/llama-4-scout": LLAMA_4_SCOUT,
}

# Convenience lookups
MODELS_BY_FAMILY: Dict[str, List[ModelCard]] = {
    "Kimi": [KIMI_K2],
    "Qwen3": [QWEN3_235B],
    "DeepSeek": [DEEPSEEK_R1_DISTILL_LLAMA_70B],
    "Llama": [LLAMA_4_SCOUT],
}

MODELS_BY_PROVIDER: Dict[ModelProvider, List[ModelCard]] = {
    ModelProvider.GROQ: [KIMI_K2],
    ModelProvider.CEREBRAS: [QWEN3_235B, DEEPSEEK_R1_DISTILL_LLAMA_70B, LLAMA_4_SCOUT],
}

REASONING_MODELS: List[ModelCard] = [
    model for model in MODEL_REGISTRY.values() 
    if model.is_reasoning_model
]

LONG_CONTEXT_MODELS: List[ModelCard] = [
    model for model in MODEL_REGISTRY.values() 
    if ModelCapability.LONG_CONTEXT in model.capabilities
]


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_model_card(model_id: str) -> Optional[ModelCard]:
    """Get model card by ID"""
    return MODEL_REGISTRY.get(model_id)


def list_models_by_family(family: str) -> List[ModelCard]:
    """Get all models from a specific family"""
    return MODELS_BY_FAMILY.get(family, [])


def list_models_by_provider(provider: Union[str, ModelProvider]) -> List[ModelCard]:
    """Get all models from a specific provider"""
    if isinstance(provider, str):
        provider = ModelProvider(provider)
    return MODELS_BY_PROVIDER.get(provider, [])


def list_models_by_capability(capability: Union[str, ModelCapability]) -> List[ModelCard]:
    """Get all models with a specific capability"""
    if isinstance(capability, str):
        capability = ModelCapability(capability)
    return [
        model for model in MODEL_REGISTRY.values()
        if capability in model.capabilities
    ]


def get_reasoning_models() -> List[ModelCard]:
    """Get all models with reasoning capabilities"""
    return REASONING_MODELS.copy()


def get_recommended_model_for_task(task: str) -> Optional[ModelCard]:
    """Get recommended model for a specific task"""
    task_lower = task.lower()
    
    # Image and multimodal tasks
    if ("image" in task_lower or "visual" in task_lower or "multimodal" in task_lower or 
        "photo" in task_lower or "picture" in task_lower or "diagram" in task_lower):
        return LLAMA_4_SCOUT
    
    # High-performance reasoning
    if "reason" in task_lower or "math" in task_lower or "logic" in task_lower:
        return QWEN3_235B
    
    # Long context tasks
    if "long" in task_lower or "document" in task_lower or "context" in task_lower:
        if "cheap" in task_lower or "budget" in task_lower:
            return QWEN3_235B
        # For very long contexts, prefer Llama 4 Scout with 1M+ tokens
        if "very long" in task_lower or "massive" in task_lower or "million" in task_lower:
            return LLAMA_4_SCOUT
        return KIMI_K2
    
    # Multilingual tasks
    if "multilingual" in task_lower or "translate" in task_lower:
        return QWEN3_235B  # Better multilingual support
    
    # Code generation
    if "code" in task_lower or "programming" in task_lower:
        return QWEN3_235B  # Excellent code capabilities
    
    # Default to high-performance model
    return QWEN3_235B


def format_model_summary() -> str:
    """Generate a formatted summary of all available models"""
    lines = [
        "🤖 OpenRouter Model Cards Summary",
        "=" * 40,
        f"Total Models: {len(MODEL_REGISTRY)}",
        f"Reasoning Models: {len(REASONING_MODELS)}",
        f"Long Context Models: {len(LONG_CONTEXT_MODELS)}",
        "",
        "📋 Available Models:",
    ]
    
    for family, models in MODELS_BY_FAMILY.items():
        lines.append(f"\n{family} Family:")
        for model in models:
            pricing = model.pricing.format_pricing() if model.pricing else "Unknown"
            context = f"{model.limits.context_length:,}" if model.limits else "Unknown"
            lines.append(f"  • {model.name} ({model.model_id})")
            lines.append(f"    Provider: {model.provider.value}")
            lines.append(f"    Context: {context} tokens")
            lines.append(f"    Pricing: {pricing}")
            lines.append(f"    Capabilities: {len(model.capabilities)} features")
    
    return "\n".join(lines)


# =============================================================================
# INTEGRATION WITH OPENROUTER_CHAT
# =============================================================================

def get_openrouter_config(model_id: str) -> Dict[str, Any]:
    """Get OpenRouter API configuration for a model"""
    model_card = get_model_card(model_id)
    if not model_card:
        raise ValueError(f"Unknown model ID: {model_id}")
    
    return model_card.get_openrouter_config()


def validate_model_for_feature(model_id: str, feature: str) -> bool:
    """Validate if a model supports a specific feature"""
    model_card = get_model_card(model_id)
    if not model_card:
        return False
    
    feature_map = {
        "structured_outputs": model_card.supports_structured_outputs,
        "tool_calling": model_card.supports_tools,
        "reasoning": model_card.is_reasoning_model,
        "long_context": ModelCapability.LONG_CONTEXT in model_card.capabilities,
        "multilingual": ModelCapability.MULTILINGUAL in model_card.capabilities,
    }
    
    return feature_map.get(feature, False)


if __name__ == "__main__":
    # Print model summary when run directly
    print(format_model_summary())
