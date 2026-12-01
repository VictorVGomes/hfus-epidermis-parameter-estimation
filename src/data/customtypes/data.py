"""Data types module.

This module defines custom type aliases used throughout the project
for improved type hinting and code clarity.

Example:
    Using the custom types in function signatures:

        from src.data.customtypes.data import Content, DatasetName, CustomName

        def process_data(content: Content) -> None:
            ...

Author:
    UNICAMP
"""

from typing import Any, Literal

# Type alias for configuration content dictionaries
# Used to describe dataset configurations and cache information
Content = dict[str, Any]

# Type alias for supported dataset names
# Currently only 'ultras' (ultrasound images) is supported
DatasetName = Literal["ultras", "ultrassompele"]

# Type alias for custom dataset names
# Used to distinguish between different dataset splits (e.g., 'train', 'val')
CustomName = str
