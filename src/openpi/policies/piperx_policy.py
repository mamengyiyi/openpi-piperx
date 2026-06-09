import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class PiperXInputs(transforms.DataTransformFn):
    """Map PiperX LeRobot observations into OpenPI's common observation format."""

    model_type: _model.ModelType
    has_left_wrist: bool = True
    has_right_wrist: bool = True

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])

        left_wrist = (
            _parse_image(data["observation/left_wrist_image"])
            if self.has_left_wrist and "observation/left_wrist_image" in data
            else np.zeros_like(base_image)
        )
        right_wrist = (
            _parse_image(data["observation/right_wrist_image"])
            if self.has_right_wrist and "observation/right_wrist_image" in data
            else np.zeros_like(base_image)
        )

        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": left_wrist,
                "right_wrist_0_rgb": right_wrist,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_ if self.has_left_wrist else np.False_,
                "right_wrist_0_rgb": np.True_ if self.has_right_wrist else np.False_,
            },
        }

        if "actions" in data:
            inputs["actions"] = data["actions"]
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class PiperXOutputs(transforms.DataTransformFn):
    """Trim OpenPI's padded action output back to PiperX action dimension."""

    action_dim: int

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}
