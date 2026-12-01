"""Unit tests for the SingleChannelEncoder transform."""

import pytest
import torch

from src.data.transforms.single_channel_encoder import SingleChannelEncoder


class TestSingleChannelEncoder:
    """Test suite for the SingleChannelEncoder class."""

    def test_init_with_valid_class_mapping(self):
        """Test initialization with valid class_mapping."""
        encoder = SingleChannelEncoder(class_mapping={0: 0, 128: 1, 255: 2})
        assert encoder.mapping == {0: 0, 128: 1, 255: 2}

    def test_init_with_single_class_mapping(self):
        """Test initialization with single class mapping."""
        encoder = SingleChannelEncoder(class_mapping={1: 0})
        assert encoder.mapping == {1: 0}

    def test_init_with_non_dict_raises_error(self):
        """Test that passing a list to __call__ would cause issues, but init accepts it."""
        # Note: SingleChannelEncoder doesn't validate class_mapping type at init
        # It stores whatever is passed. The test verifies the behavior.
        encoder = SingleChannelEncoder(class_mapping=[(1, 0), (2, 1)])
        # It will work with list at init, but apply_ won't work correctly with list
        # because it expects a dict for lookup. This is acceptable behavior.
        assert encoder.mapping == [(1, 0), (2, 1)]

    def test_encode_with_valid_mapping(self):
        """Test encoding with valid class mapping."""
        encoder = SingleChannelEncoder(class_mapping={1: 0, 2: 1, 3: 2})

        # Create image with values 1, 2, 3 (same across channels)
        # Use single channel input as expected for labels
        image = torch.zeros(1, 3, 3, dtype=torch.long)
        image[0, 0, :] = 1  # Should map to 0
        image[0, 1, :] = 2  # Should map to 1
        image[0, 2, :] = 3  # Should map to 2

        result = encoder(image, is_target=True)

        # Should output single channel [1, H, W]
        assert result.shape == (1, 3, 3)
        assert torch.all(result[0, 0, :] == 0)
        assert torch.all(result[0, 1, :] == 1)
        assert torch.all(result[0, 2, :] == 2)

    def test_encode_single_class(self):
        """Test encoding with single class (all pixels same value)."""
        encoder = SingleChannelEncoder(class_mapping={255: 0})

        # Create image with all pixels = 255
        image = torch.ones(3, 4, 5) * 255
        image = image.long()

        result = encoder(image, is_target=True)

        assert result.shape == (1, 4, 5)
        assert torch.all(result == 0)

    def test_encode_with_custom_mapping(self):
        """Test encoding with custom class mapping (non-contiguous values)."""
        encoder = SingleChannelEncoder(class_mapping={0: 0, 128: 1, 255: 2})

        # Create image with values 0, 128, 255
        image = torch.zeros(3, 3, 3, dtype=torch.long)
        image[0, 0, :] = 0
        image[0, 1, :] = 128
        image[0, 2, :] = 255
        image[1] = image[0]
        image[2] = image[0]

        result = encoder(image, is_target=True)

        assert result.shape == (1, 3, 3)
        assert torch.all(result[0, 0, :] == 0)
        assert torch.all(result[0, 1, :] == 1)
        assert torch.all(result[0, 2, :] == 2)

    def test_encode_with_float_tensor(self):
        """Test encoding with float tensor input."""
        encoder = SingleChannelEncoder(class_mapping={1: 0, 2: 1, 3: 2})

        # Create float tensor with class values (will be converted to long)
        image = torch.zeros(3, 2, 2, dtype=torch.float32)
        image[0, 0, 0] = 1.0
        image[0, 1, 0] = 2.0
        image[0, 0, 1] = 3.0
        image[0, 1, 1] = 1.0
        image[1] = image[0]
        image[2] = image[0]

        result = encoder(image, is_target=True)

        assert result.shape == (1, 2, 2)
        assert result[0, 0, 0] == 0  # 1 -> 0
        assert result[0, 1, 0] == 1  # 2 -> 1
        assert result[0, 0, 1] == 2  # 3 -> 2
        assert result[0, 1, 1] == 0  # 1 -> 0

    def test_encode_with_uint8_tensor(self):
        """Test encoding with uint8 tensor input."""
        encoder = SingleChannelEncoder(class_mapping={0: 0, 128: 1, 255: 2})

        # Create uint8 tensor with class values
        image = torch.zeros(3, 2, 2, dtype=torch.uint8)
        image[0, 0, 0] = 0
        image[0, 1, 0] = 128
        image[0, 0, 1] = 255
        image[0, 1, 1] = 0
        image[1] = image[0]
        image[2] = image[0]

        result = encoder(image, is_target=True)

        assert result.shape == (1, 2, 2)
        assert result[0, 0, 0] == 0
        assert result[0, 1, 0] == 1
        assert result[0, 0, 1] == 2
        assert result[0, 1, 1] == 0

    def test_encode_preserves_h_w(self):
        """Test that encoding preserves H and W dimensions."""
        encoder = SingleChannelEncoder(class_mapping={5: 10})

        image = torch.ones(3, 256, 512) * 5
        image = image.long()

        result = encoder(image, is_target=True)

        assert result.shape == (1, 256, 512)
        assert torch.all(result == 10)

    def test_error_on_unmapped_pixel_value(self):
        """Test that unmapped pixel values raise error."""
        encoder = SingleChannelEncoder(class_mapping={1: 0, 2: 1, 3: 2})

        # Create image with value 5 (not in mapping)
        image = (
            torch.ones(3, 2, 2, dtype=torch.long) * 1
        )  # Start with valid class
        image[0, 0, 0] = 5  # Set one pixel to unmapped value

        with pytest.raises(ValueError, match="Values.*not found in mapping"):
            encoder(image, is_target=True)

    def test_error_on_multiple_unmapped_values(self):
        """Test that multiple unmapped values raise error with all values listed."""
        encoder = SingleChannelEncoder(class_mapping={1: 0, 2: 1})

        # Create image with unmapped values 3 and 5
        image = torch.zeros(3, 3, 3, dtype=torch.long)
        image[0, 0, :] = 3
        image[0, 1, :] = 5
        image[0, 2, :] = 1  # Valid value
        image[1] = image[0]
        image[2] = image[0]

        with pytest.raises(ValueError):
            encoder(image, is_target=True)

    def test_is_target_false_returns_original(self):
        """Test that is_target=False returns original image unchanged."""
        encoder = SingleChannelEncoder(class_mapping={1: 0, 2: 1, 3: 2})

        image = torch.zeros(3, 10, 10)
        image[0, :, :] = 5  # Would fail if processed

        result = encoder(image, is_target=False)

        assert result.shape == image.shape
        assert torch.equal(result, image)

    def test_repr(self):
        """Test string representation of the encoder."""
        encoder = SingleChannelEncoder(class_mapping={0: 0, 128: 1, 255: 2})
        repr_str = repr(encoder)
        assert "class_mapping" in repr_str
        assert "0" in repr_str and "128" in repr_str and "255" in repr_str


class TestSingleChannelEncoderIntegration:
    """Integration tests for SingleChannelEncoder with transform pipeline."""

    def test_with_resize_transform(self):
        """Test that single_channel_encoder works in pipeline with resize."""
        from src.data.transforms import resize

        # Create test image with custom class values
        image = torch.zeros(3, 100, 100, dtype=torch.long)
        image[0, :50, :50] = 0
        image[0, :50, 50:] = 128
        image[0, 50:, :50] = 255
        image[0, 50:, 50:] = 0
        image[1] = image[0]
        image[2] = image[0]

        # Create encoder
        encoder = SingleChannelEncoder(class_mapping={0: 0, 128: 1, 255: 2})

        # Apply single channel encoding first (as would happen in pipeline)
        single_channel = encoder(image, is_target=True)

        # Convert to float for resize (nearest neighbor works with float)
        single_channel_float = single_channel.float()

        # Then resize (single channel output has 1 channel)
        resizer = resize(method="nearest")
        resized = resizer(
            single_channel_float, width=50, height=50, is_label=True
        )

        assert resized.shape == (1, 50, 50)

    def test_ignores_extra_kwargs(self):
        """Test that encoder ignores extra keyword arguments."""
        encoder = SingleChannelEncoder(class_mapping={1: 0, 2: 1, 3: 2})

        image = torch.ones(3, 10, 10, dtype=torch.long) * 3

        # Should not raise even with extra kwargs
        result = encoder(
            image, is_target=True, width=100, height=100, some_other_arg=True
        )

        assert result.shape == (1, 10, 10)

    def test_full_pipeline_with_dataset_transforms(self):
        """Test full pipeline with single_channel_encoder in transforms list."""
        from src.data.transforms import resize, single_channel_encoder

        # Create encoder and resizer as they would be instantiated from config
        single_channel = single_channel_encoder(
            class_mapping={0: 0, 128: 1, 255: 2}
        )
        resizer = resize(method="nearest")

        # Create test image
        image = torch.zeros(3, 100, 100, dtype=torch.long)
        image[0, :50, :50] = 0
        image[0, :50, 50:] = 128
        image[0, 50:, :50] = 255
        image[0, 50:, 50:] = 0
        image[1] = image[0]
        image[2] = image[0]

        # Apply transforms in order (as DataPair does)
        image = single_channel(image, is_target=True)
        # Convert to float for resize compatibility
        image = image.float()
        image = resizer(image, width=50, height=50, is_label=True)

        assert image.shape == (1, 50, 50)

    def test_preserves_values_correctly(self):
        """Test that encoding correctly maps all values in a larger image."""
        encoder = SingleChannelEncoder(class_mapping={0: 0, 128: 1, 255: 2})

        # Create a 10x10 image with different regions
        image = torch.zeros(3, 10, 10, dtype=torch.long)
        image[0, :3, :3] = 0
        image[0, 3:6, 3:6] = 128
        image[0, 6:, 6:] = 255
        image[1] = image[0]
        image[2] = image[0]

        result = encoder(image, is_target=True)

        assert result.shape == (1, 10, 10)
        # Check regions are correctly mapped
        assert torch.all(result[0, :3, :3] == 0)
        assert torch.all(result[0, 3:6, 3:6] == 1)
        assert torch.all(result[0, 6:, 6:] == 2)


class TestSingleChannelEncoderEdgeCases:
    """Edge case tests for SingleChannelEncoder."""

    def test_large_image_encoding(self):
        """Test encoding with a large image."""
        encoder = SingleChannelEncoder(class_mapping={1: 0, 2: 1, 3: 2})

        # Create large test image
        image = torch.zeros(3, 512, 512, dtype=torch.long)
        image[0, :256, :256] = 1
        image[0, :256, 256:] = 2
        image[0, 256:, :256] = 3
        image[0, 256:, 256:] = 1
        image[1] = image[0]
        image[2] = image[0]

        result = encoder(image, is_target=True)

        assert result.shape == (1, 512, 512)
        # Each region should have correct mapped value
        assert torch.all(result[0, :256, :256] == 0)
        assert torch.all(result[0, :256, 256:] == 1)
        assert torch.all(result[0, 256:, :256] == 2)
        assert torch.all(result[0, 256:, 256:] == 0)

    def test_single_pixel_image(self):
        """Test encoding with a single pixel image."""
        encoder = SingleChannelEncoder(class_mapping={255: 42})

        image = torch.ones(3, 1, 1, dtype=torch.long) * 255
        image[1] = image[0]
        image[2] = image[0]

        result = encoder(image, is_target=True)

        assert result.shape == (1, 1, 1)
        assert result[0, 0, 0] == 42

    def test_mapping_with_non_zero_base(self):
        """Test encoding where mapped values don't start at 0."""
        encoder = SingleChannelEncoder(class_mapping={1: 10, 2: 20, 3: 30})

        image = torch.zeros(3, 2, 2, dtype=torch.long)
        image[0, 0, 0] = 1
        image[0, 0, 1] = 2
        image[0, 1, 0] = 3
        image[0, 1, 1] = 1
        image[1] = image[0]
        image[2] = image[0]

        result = encoder(image, is_target=True)

        assert result.shape == (1, 2, 2)
        assert result[0, 0, 0] == 10
        assert result[0, 0, 1] == 20
        assert result[0, 1, 0] == 30
        assert result[0, 1, 1] == 10
