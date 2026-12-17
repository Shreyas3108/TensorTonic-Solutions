import jax
import jax.numpy as jnp
from functools import partial


@partial(jax.jit, static_argnames=("L",))
def _pad(tokens, lengths, L, pad_id):

    # Step 1: Calculate starting indices
    starts = jnp.cumsum(lengths) - lengths

    # Step 2: Generate column positions
    cols = jnp.arange(L)

    # Step 3: Broadcast to generate indices
    indices = starts[:, None] + cols

    # Step 4: Generate boolean mask
    mask = cols < lengths[:, None]

    # Step 5: Prevent out-of-bound indexing
    indices = jnp.clip(indices, 0, tokens.shape[0] - 1)

    # Step 6: Gather tokens and apply padding
    padded = jnp.where(mask, tokens[indices], pad_id)

    return {"tokens": padded, "mask": mask}


def pad_to_bucket(tokens, lengths, buckets, pad_id):

    max_len = int(jnp.max(lengths))
    L = min(b for b in buckets if b >= max_len)

    return _pad(tokens, lengths, L, pad_id)