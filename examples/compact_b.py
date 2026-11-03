# SPDX-License-Identifier: Apache-2.0
"""Fixed-address compact B storage; run on an allocated GPU."""

import torch

from loraforge.ops import row_expand
from loraforge.runtime import CompactBStore

store = CompactBStore(
    {"adapter": torch.ones(8, 3, dtype=torch.bfloat16)}, 1, device="cuda:0"
)
store.bind(0, "adapter")
z = torch.ones(1, 8, dtype=torch.bfloat16, device="cuda:0")
y = torch.zeros(1, 8, dtype=torch.bfloat16, device="cuda:0")


def indices(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda:0")


with store.borrow() as view:
    row_expand(
        z,
        output=y,
        **vars(view),
        segment_indptr=indices([0, 1]),
        segment_slots=indices([0]),
        token_indices=indices([0]),
        slice_offsets=indices([0, 8]),
        segment_count=indices([1]),
    )
torch.testing.assert_close(y, torch.full_like(y, 3), rtol=0, atol=0)
print(f"compact B: {store.tensor_bytes} bytes including slot metadata")
