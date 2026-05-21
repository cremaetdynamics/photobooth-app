import logging
from io import BytesIO

from google import genai
from PIL import Image

from ...services.mediaprocessing.types import ProcessingTarget
from .. import hookimpl
from ..base_plugin import BaseFilter
from .config import AiFilter, FilterAiConfig

logger = logging.getLogger(__name__)


class FilterAi(BaseFilter[FilterAiConfig]):
    def __init__(self):
        super().__init__()

        self._config: FilterAiConfig = FilterAiConfig()

    @hookimpl
    def mp_avail_filter(self) -> list[str]:
        return list(sorted(self.unify(f.name) for f in self._config.filters))

    @hookimpl
    def mp_userselectable_filter(self) -> list[str]:
        return self.mp_avail_filter()

    @hookimpl
    def mp_filter_pipeline_step(self, image: Image.Image, plugin_filter: str, target: ProcessingTarget) -> Image.Image | None:
        # Resolve filter name.
        filter_name = self.deunify(plugin_filter)
        if not filter_name:
            return None

        # Skip AI processing for preview/stream images.
        if target != ProcessingTarget.STILL:
            logger.debug(f"Skipping AI filter {filter_name} on non-still image")
            return image

        # Find AI filter configuration.
        filter = self.find_filter_by_name(filter_name)
        if not filter:
            logger.error(f"AI filter {filter_name} not found in configuration")
            return None

        # Call Google GenAI API to process the image.
        client = genai.Client(api_key=self._config.api_key)
        prompt = filter.prompt
        model = self._config.model
        result = client.models.generate_content(model=model, contents=[image, prompt])

        if result.candidates:
            candidate = result.candidates[0]
            if candidate.content and candidate.content.parts:
                image_parts = [part.inline_data.data for part in candidate.content.parts if part.inline_data]
                if image_parts and image_parts[0]:
                    filtered_image = Image.open(BytesIO(image_parts[0]))
                    return filtered_image

        # If we reach here, something went wrong.
        logger.error(f"Unable to retrieve image data from AI model {model} for filter {filter_name}")
        return None

    def find_filter_by_name(self, name: str) -> AiFilter | None:
        for filter in self._config.filters:
            if filter.name == name:
                return filter
        return None
