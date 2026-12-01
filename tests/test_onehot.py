"""Unit tests for the OneHotEncoder transform."""

import pytest
import torch

from src.data.transforms.onehot import OneHotEncoder


class TestOneHotEncoder:
    """Test suite for the OneHotEncoder class."""

    def test_init_with_class_mapping(self):
        """Test initialization with class_mapping."""
        encoder = OneHotEncoder(class_mapping={1: 0, 2: 1, 3: 2})
        assert encoder.class_mapping == {1: 0, 2: 1, 3: 2}
        assert encoder.num_classes == 3

    def test_init_with_num_classes_only(self):
        """Test initialization with num_classes only (uses default 1-indexed mapping)."""
        encoder = OneHotEncoder(num_classes=5)
        assert encoder.class_mapping == {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
        assert encoder.num_classes == 5

    def test_init_with_num_classes_one(self):
        """Test initialization with num_classes=1."""
        encoder = OneHotEncoder(num_classes=1)
        assert encoder.class_mapping == {1: 0}
        assert encoder.num_classes == 1

    def test_init_raises_error_without_args(self):
        """Test that providing neither class_mapping nor num_classes raises error."""
        with pytest.raises(
            ValueError,
            match="Either `class_mapping` or `num_classes` must be provided",
        ):
            OneHotEncoder()

    def test_init_raises_error_for_zero_num_classes(self):
        """Test that num_classes=0 raises ValueError."""
        with pytest.raises(
            ValueError, match="`num_classes` must be at least 1"
        ):
            OneHotEncoder(num_classes=0)

    def test_init_raises_error_for_negative_num_classes(self):
        """Test that negative num_classes raises ValueError."""
        with pytest.raises(
            ValueError, match="`num_classes` must be at least 1"
        ):
            OneHotEncoder(num_classes=-1)

    def test_init_raises_error_for_empty_class_mapping(self):
        """Test that empty class_mapping raises ValueError."""
        with pytest.raises(
            ValueError, match="`class_mapping` cannot be empty"
        ):
            OneHotEncoder(class_mapping={})

    def test_init_raises_error_for_invalid_mapping_type(self):
        """Test that non-dict class_mapping raises TypeError."""
        with pytest.raises(TypeError, match="`class_mapping` must be a dict"):
            OneHotEncoder(class_mapping=[(1, 0), (2, 1)])

    def test_init_raises_error_for_negative_channel_index(self):
        """Test that negative channel index raises ValueError."""
        with pytest.raises(
            ValueError, match="Channel indices must be non-negative integers"
        ):
            OneHotEncoder(class_mapping={1: 0, 2: -1})

    def test_encode_with_custom_mapping(self):
        """Test encoding with custom class mapping."""
        encoder = OneHotEncoder(class_mapping={10: 0, 20: 1, 30: 2})

        # Create image with values 10, 20, 30
        image = torch.zeros(3, 3, 3)
        image[0, 0, :] = 10  # Should map to channel 0
        image[0, 1, :] = 20  # Should map to channel 1
        image[0, 2, :] = 30  # Should map to channel 2
        image[1] = image[0]
        image[2] = image[0]

        result = encoder(image, is_target=True)

        assert result.shape == (3, 3, 3)
        # Check channel 0 (for value 10)
        assert torch.all(result[0, 0, :] == 1)
        assert torch.all(result[0, 1, :] == 0)
        # Check channel 1 (for value 20)
        assert torch.all(result[1, 1, :] == 1)
        assert torch.all(result[1, 0, :] == 0)
        # Check channel 2 (for value 30)
        assert torch.all(result[2, 2, :] == 1)
        assert torch.all(result[2, 0, :] == 0)

    def test_encode_with_default_mapping(self):
        """Test encoding with default 1-indexed mapping."""
        encoder = OneHotEncoder(num_classes=3)

        # Create image with values 1, 2, 3
        image = torch.zeros(3, 3, 3)
        image[0, 0, :] = 1  # Should map to channel 0
        image[0, 1, :] = 2  # Should map to channel 1
        image[0, 2, :] = 3  # Should map to channel 2
        image[1] = image[0]
        image[2] = image[0]

        result = encoder(image, is_target=True)

        assert result.shape == (3, 3, 3)
        # Check channel 0 (for value 1)
        assert torch.all(result[0, 0, :] == 1)
        # Check channel 1 (for value 2)
        assert torch.all(result[1, 1, :] == 1)
        # Check channel 2 (for value 3)
        assert torch.all(result[2, 2, :] == 1)

    def test_encode_single_class(self):
        """Test encoding with single class (num_classes=1)."""
        encoder = OneHotEncoder(num_classes=1)

        # Create a 3x3x3 image with all pixels having class 1
        image = torch.ones(3, 3, 3) * 1

        result = encoder(image, is_target=True)

        assert result.shape == (1, 3, 3)
        assert torch.all(result == 1)

    def test_encode_with_non_contiguous_channels(self):
        """Test encoding where channels are not contiguous."""
        encoder = OneHotEncoder(class_mapping={0: 0, 100: 1, 255: 2})

        # Create image with values 0, 100, 255
        image = torch.zeros(3, 3, 3)
        image[0, 0, :] = 0  # Should map to channel 0
        image[0, 1, :] = 100  # Should map to channel 1
        image[0, 2, :] = 255  # Should map to channel 2
        image[1] = image[0]
        image[2] = image[0]

        result = encoder(image, is_target=True)

        assert result.shape == (3, 3, 3)
        assert torch.all(result[0, 0, :] == 1)
        assert torch.all(result[1, 1, :] == 1)
        assert torch.all(result[2, 2, :] == 1)

    def test_encode_with_float_tensor(self):
        """Test encoding with float tensor input."""
        encoder = OneHotEncoder(class_mapping={1: 0, 2: 1, 3: 2})

        # Create float tensor with class values
        image = torch.zeros(3, 2, 2, dtype=torch.float32)
        image[0, 0, 0] = 1.0
        image[0, 1, 0] = 2.0
        image[0, 0, 1] = 3.0
        image[0, 1, 1] = 1.0
        image[1] = image[0]
        image[2] = image[0]

        result = encoder(image, is_target=True)

        assert result.shape == (3, 2, 2)
        assert result.dtype == torch.float32

        # Class 1 (index 0) at (0, 0) and (1, 1)
        assert result[0, 0, 0] == 1.0
        assert result[0, 1, 1] == 1.0
        assert result[1, 0, 0] == 0.0

        # Class 2 (index 1) at (1, 0)
        assert result[1, 1, 0] == 1.0
        assert result[0, 1, 0] == 0.0

        # Class 3 (index 2) at (0, 1)
        assert result[2, 0, 1] == 1.0
        assert result[0, 0, 1] == 0.0

    def test_encode_preserves_shape_except_channel(self):
        """Test that encoding preserves H and W dimensions."""
        encoder = OneHotEncoder(
            class_mapping={5: 4}
        )  # Class 5 maps to channel 4

        image = torch.ones(3, 256, 512) * 5

        result = encoder(image, is_target=True)

        assert result.shape == (5, 256, 512)
        assert result[4, :, :].sum() == 256 * 512  # Channel 4 should be all 1s
        assert (
            result.sum() == 256 * 512
        )  # Total sum should be H*W (one per pixel)

    def test_error_on_unmapped_pixel_value(self):
        """Test that unmapped pixel values raise error."""
        encoder = OneHotEncoder(class_mapping={1: 0, 2: 1, 3: 2})

        # Create image initialized with valid class value 1, then set one pixel to unmapped value 5
        image = torch.ones(3, 2, 2)  # Start with valid class 1
        image[0, 0, 0] = 5  # Set one pixel to unmapped value

        with pytest.raises(
            ValueError, match="Found pixel value 5 not in class_mapping"
        ):
            encoder(image, is_target=True)

    def test_repr(self):
        """Test string representation of the encoder."""
        encoder = OneHotEncoder(class_mapping={1: 0, 2: 1, 3: 2})
        repr_str = repr(encoder)
        assert "OneHotEncoder" in repr_str
        assert "class_mapping" in repr_str

    def test_encode_with_uint8_tensor(self):
        """Test encoding with uint8 tensor input."""
        encoder = OneHotEncoder(class_mapping={1: 0, 2: 1, 3: 2})

        # Create uint8 tensor with class values
        image = torch.zeros(3, 2, 2, dtype=torch.uint8)
        image[0, 0, 0] = 1
        image[0, 1, 0] = 2
        image[0, 0, 1] = 3
        image[0, 1, 1] = 1
        image[1] = image[0]
        image[2] = image[0]

        result = encoder(image, is_target=True)

        assert result.shape == (3, 2, 2)
        assert result[0, 0, 0] == 1
        assert result[1, 1, 0] == 1
        assert result[2, 0, 1] == 1


class TestOneHotEncoderIntegration:
    """Integration tests for OneHotEncoder with transform pipeline."""

    def test_with_resize_transform(self):
        """Test that one_hot_encode works in pipeline with resize."""
        from src.data.transforms import resize

        # Create test image with custom class values
        image = torch.zeros(3, 100, 100, dtype=torch.float32)
        image[0, :50, :50] = 1
        image[0, :50, 50:] = 2
        image[0, 50:, :50] = 3
        image[0, 50:, 50:] = 1
        image[1] = image[0]
        image[2] = image[0]

        # Create encoder
        encoder = OneHotEncoder(class_mapping={1: 0, 2: 1, 3: 2})

        # Apply one-hot encoding first (as would happen in pipeline)
        one_hot = encoder(image, is_target=True)

        # Then resize (one-hot output has num_classes channels)
        resizer = resize(method="nearest")
        resized = resizer(one_hot, width=50, height=50, is_target=True)

        assert resized.shape == (3, 50, 50)
        # Verify one-hot encoding worked correctly
        assert resized.sum() == 50 * 50  # One per pixel

    def test_ignores_extra_kwargs(self):
        """Test that encoder ignores extra keyword arguments."""
        encoder = OneHotEncoder(class_mapping={1: 0, 2: 1, 3: 2})

        image = torch.ones(3, 10, 10) * 3

        # Should not raise even with extra kwargs
        result = encoder(
            image, is_target=True, width=100, height=100, some_other_arg=True
        )

        assert result.shape == (3, 10, 10)

    def test_full_pipeline_with_dataset_transforms(self):
        """Test full pipeline with one_hot_encode in transforms list."""
        from src.data.transforms import one_hot_encode, resize

        # Create encoder and resizer as they would be instantiated from config
        one_hot = one_hot_encode(class_mapping={1: 0, 2: 1, 3: 2, 4: 3})
        resizer = resize(method="nearest")

        # Create test image
        image = torch.zeros(3, 100, 100, dtype=torch.float32)
        image[0, :50, :50] = 1
        image[0, :50, 50:] = 2
        image[0, 50:, :50] = 3
        image[0, 50:, 50:] = 4
        image[1] = image[0]
        image[2] = image[0]

        # Apply transforms in order (as DataPair does)
        image = one_hot(image, is_target=True)
        image = resizer(image, width=50, height=50, is_target=True)

        assert image.shape == (4, 50, 50)

    def test_is_label_false_returns_original(self):
        """Test that is_target=False returns original image unchanged."""
        encoder = OneHotEncoder(class_mapping={1: 0, 2: 1, 3: 2})

        image = torch.zeros(3, 10, 10)
        image[0, :, :] = 5  # Would fail if processed

        result = encoder(image, is_target=False)

        assert result.shape == image.shape
        assert torch.equal(result, image)
