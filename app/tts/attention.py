"""Static attention masks for the pinned CosyVoice2 acoustic decoder."""

from functools import lru_cache


def static_chunk_masks(original, geometry):
    # Only geometry is independent of the input. Never cache the padding mask.
    cached_geometry = lru_cache(maxsize=1)(geometry)

    def build(xs, masks, use_dynamic_chunk, use_dynamic_left_chunk, decoding_chunk_size,
              static_chunk_size, num_decoding_left_chunks, enable_full_context=True):
        if use_dynamic_chunk or use_dynamic_left_chunk or decoding_chunk_size or num_decoding_left_chunks != -1:
            return original(xs, masks, use_dynamic_chunk, use_dynamic_left_chunk, decoding_chunk_size,
                            static_chunk_size, num_decoding_left_chunks, enable_full_context)
        allowed = masks
        if static_chunk_size > 0:
            length = xs.size(1)
            # Bound the one cached boolean tensor to 4 MiB.
            make = cached_geometry if length <= 2048 else geometry
            allowed = masks & make(length, static_chunk_size, -1, xs.device)
        # The upstream helper repairs fully masked rows after a GPU-to-host
        # scalar read. Do the same repair on-device at every denoising step.
        return allowed | ~allowed.any(dim=-1, keepdim=True)

    return build
