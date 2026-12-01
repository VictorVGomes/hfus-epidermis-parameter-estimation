"""Custom data types module.

This module defines type aliases used throughout the project
for improved type hinting and code clarity.

Types:
    Content: Configuration dictionary with dataset parameters.
    DatasetName: Supported dataset name literals.
    CustomName: Custom dataset split names (e.g., 'train', 'val').

Example:
    Using custom types in function signatures:

        from src.data.customtypes import Content, DatasetName, CustomName

        def process_data(content: Content, name: DatasetName) -> CustomName:
            ...

Author:
    UNICAMP
"""
