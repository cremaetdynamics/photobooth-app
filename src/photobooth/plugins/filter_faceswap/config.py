from pydantic_settings import SettingsConfigDict

from ... import CONFIG_PATH
from ...services.config.baseconfig import BaseConfig

########################################################################################################################


class FilterFaceswapConfig(BaseConfig):
    model_config = SettingsConfigDict(
        title="FaceSwap Filter Plugin Config",
        json_file=f"{CONFIG_PATH}plugin_filter_faceswap.json",
        env_prefix="filter-faceswap-",
    )
