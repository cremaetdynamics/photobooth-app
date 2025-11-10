from dataclasses import dataclass
from typing import Literal

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from ... import CONFIG_PATH
from ...services.config.baseconfig import BaseConfig

########################################################################################################################

AvailableModels = Literal["gemini-2.5-flash-image",]
"""List of available AI models."""

########################################################################################################################


@dataclass
class AiFilter:
    """Defines an AI filter configuration."""

    name: str = Field(
        default="Unnamed AI Filter",
        description="Name of the AI filter.",
    )
    prompt: str = Field(
        default="Replace the <input> with <output>",
        description="Prompt to use for the AI filter. Works best if written in English language.",
    )


DEFAULT_AI_FILTERS = [
    AiFilter(
        name="Dibujos Animados",
        prompt="Redraw the provided photograph into a cartoonish sketch. Remove the background and focus on bold outlines and simplified features. Use a limited color palette with flat colors and minimal shading.",
    ),
    AiFilter(
        name="Van-Gogh Style",
        prompt="Transform the provided photograph into the artistic style of Vincent van Gogh's 'Starry Night'. Preserve the original composition, but render all elements with swirling, impasto brushstrokes and a dramatic palette of deep blues and bright yellows.",
    ),
    AiFilter(
        name="Superhéroes",
        prompt="Reimagine the provided photograph as a panel from a superhero comic book. Preserve the original composition, but render characters with exaggerated muscular features, bold colors, and dramatic lighting, incorporating comic-style effects such as halftone dots and action lines.",
    ),
    AiFilter(
        name="Anime",
        prompt="Anime style, group of friends taking a selfie, vibrant colors, bright sunny day, soft volumetric lighting, detailed facial expressions and clothing, dynamic composition, city background, subtle lens flare. Maintain original subject poses and expressions.",
    ),
    AiFilter(
        name="Astronautas",
        prompt="A realistic, high-definition photograph of an astronaut crew inside a futuristic spaceship cockpit, wearing detailed white and blue spacesuits. The composition, poses, expressions, and hats of the original subjects must be strictly maintained. Bright, clean interior lighting, sharp focus, high-tech details in the background.",
    ),
    AiFilter(
        name="Caricatura",
        prompt="A vibrant, exaggerated caricature painting. Large heads, emphasized facial features, and a glossy, digital art style. Maintain original subject poses, expressions, and composition.",
    ),
    AiFilter(
        name="Arcilla",
        prompt="Claymation style, stop-motion animation look. Render subjects as detailed plasticine figures with visible textures and fingerprints. Soft, studio lighting. Maintain original subject poses, expressions, and composition.",
    ),
    AiFilter(
        name="Comic",
        prompt="Classic American comic book style. Bold black outlines (linework), halftone dot patterns (Ben Day dots) for shading, and vibrant, flat colors. Maintain original subject poses, expressions, and composition.",
    ),
    AiFilter(
        name="Aventurero",
        prompt="80s action movie poster art, pulp adventure style. Gritty, painterly texture, dramatic cinematic lighting, and intense, saturated colors. Maintain original subject poses, expressions, and composition.",
    ),
    AiFilter(
        name="Impasto",
        prompt="Impasto oil painting. Thick, visible, textured brushstrokes. Rich, vibrant colors. The entire scene, including subjects, should look like a heavy canvas painting. Maintain original subject poses, expressions, and composition.",
    ),
    AiFilter(
        name="Infantil",
        prompt="Modern 3D animated movie style, like Pixar or Dreamworks. Subjects transformed into stylized 3D characters with large expressive eyes, soft textures, and warm, cinematic lighting. Maintain original subject poses, expressions, and composition.",
    ),
    AiFilter(
        name="Estatuas de Mármol",
        prompt="Subjects rendered as classical white marble statues. Detailed sculptural forms, smooth stone texture, set against a dark, museum-like background with dramatic spotlighting. Maintain original subject poses, expressions, and composition.",
    ),
    AiFilter(
        name="Medieval",
        prompt="Fantasy RPG portrait style, digital painting. Subjects are wearing detailed medieval armor and clothing. Epic, cinematic lighting with a fantasy backdrop (e.g., castle interior, battlefield). Maintain original subject poses, expressions, and composition.",
    ),
    AiFilter(
        name="Neotokyo",
        prompt="Cyberpunk Neotokyo style. Subjects have futuristic cybernetic enhancements, set in a dark, rainy city scene illuminated by bright, colorful neon signs. High-tech, gritty atmosphere. Maintain original subject poses, expressions, and composition.",
    ),
    AiFilter(
        name="Bocetado a lápiz",
        prompt="A detailed, realistic graphite pencil sketch on white paper. Monochrome, with clear shading, cross-hatching, and fine lines. Hand-drawn sketchbook aesthetic. Maintain original subject poses, expressions, and composition.",
    ),
]

########################################################################################################################


class FilterAiConfig(BaseConfig):
    model_config = SettingsConfigDict(
        title="AI Filter Plugin Config",
        json_file=f"{CONFIG_PATH}plugin_filter_ai.json",
        env_prefix="filter-ai-",
    )
    api_key: str = Field(
        default="",
        description="API Key for Google GenAI API.",
    )
    model: AvailableModels = Field(
        default="gemini-2.5-flash-image",
        description="AI Model to use for image generation.",
    )
    filters: list[AiFilter] = Field(
        default=DEFAULT_AI_FILTERS,
        description="List of available AI filters.",
    )
