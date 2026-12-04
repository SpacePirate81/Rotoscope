"""Read SAM 2.1 object_score_logits. Proposal: keep for Phase 2, pending Wil's OK.

The reader only reads. It does not write into SAM's state and it does not call SAM.
"""

from __future__ import annotations

SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"

STATE_KEYS = ("output_dict_per_obj", "obj_idx_to_id")
OUTPUT_KEYS = ("cond_frame_outputs", "non_cond_frame_outputs")
SCORE_KEY = "object_score_logits"


class SP5LayoutError(RuntimeError):
    """The stored SAM state does not have the keys this reader needs."""


def check_state_layout(inference_state) -> None:
    """Raise SP5LayoutError with a plain sentence if any key the reader needs is missing."""
    if not isinstance(inference_state, dict):
        raise SP5LayoutError(
            f"SAM state is not a dict, so the score cannot be read. Commit {SAM2_COMMIT}."
        )
    missing = [key for key in STATE_KEYS if key not in inference_state]
    if missing:
        names = ", ".join(missing)
        raise SP5LayoutError(
            f"SAM state is missing {names}. Commit {SAM2_COMMIT}."
        )
    per_obj = inference_state["output_dict_per_obj"]
    if not isinstance(per_obj, dict) or len(per_obj) == 0:
        raise SP5LayoutError(
            f"SAM state output_dict_per_obj has no objects. Commit {SAM2_COMMIT}."
        )
    id_map = inference_state["obj_idx_to_id"]
    if not isinstance(id_map, dict) or len(id_map) == 0:
        raise SP5LayoutError(
            f"SAM state obj_idx_to_id has no objects. Commit {SAM2_COMMIT}."
        )
    for obj_idx, obj_out in per_obj.items():
        if not isinstance(obj_out, dict):
            raise SP5LayoutError(
                f"SAM state output_dict_per_obj[{obj_idx}] is not a dict. Commit {SAM2_COMMIT}."
            )
        missing_out = [key for key in OUTPUT_KEYS if key not in obj_out]
        if missing_out:
            names = ", ".join(missing_out)
            raise SP5LayoutError(
                f"SAM state output_dict_per_obj[{obj_idx}] is missing {names}. Commit {SAM2_COMMIT}."
            )


def _one_score(stored, obj_id: int, frame_idx: int) -> float:
    if not isinstance(stored, dict) or SCORE_KEY not in stored:
        raise SP5LayoutError(
            f"SAM stored output for object {obj_id} on frame {frame_idx} has no {SCORE_KEY}. Commit {SAM2_COMMIT}."
        )
    score = stored[SCORE_KEY]
    if score is None or not hasattr(score, "shape"):
        raise SP5LayoutError(
            f"SAM {SCORE_KEY} for object {obj_id} on frame {frame_idx} is not a tensor. Commit {SAM2_COMMIT}."
        )
    flat = score.detach().float().reshape(-1)
    count = int(flat.numel())
    if count != 1:
        raise SP5LayoutError(
            f"object_score_logits for object {obj_id} on frame {frame_idx} has shape {tuple(score.shape)}, which is more than one value. Commit {SAM2_COMMIT}."
        )
    value = float(flat.item())
    return value


def read_frame_scores(inference_state, frame_idx: int) -> dict[int, float | None]:
    """Return {obj_id: object_score_logit} for one frame, read from SAM's stored outputs.

    Looks in output_dict_per_obj[obj_idx]['cond_frame_outputs'] first, then
    ['non_cond_frame_outputs'], for the given frame_idx. Maps obj_idx back to obj_id
    with inference_state['obj_idx_to_id']. Returns None for a track with no stored output
    on that frame, and the caller treats None as a failure of gate item 1.
    """
    per_obj = inference_state.get("output_dict_per_obj", {})
    id_map = inference_state.get("obj_idx_to_id", {})
    found: dict[int, float | None] = {}
    for obj_idx, obj_id in id_map.items():
        obj_key = int(obj_id)
        obj_out = per_obj.get(obj_idx)
        if not isinstance(obj_out, dict):
            found[obj_key] = None
            continue
        stored = None
        cond = obj_out.get("cond_frame_outputs")
        non = obj_out.get("non_cond_frame_outputs")
        if isinstance(cond, dict) and frame_idx in cond:
            stored = cond.get(frame_idx)
        elif isinstance(non, dict) and frame_idx in non:
            stored = non.get(frame_idx)
        if stored is None:
            found[obj_key] = None
            continue
        found[obj_key] = _one_score(stored, obj_key, int(frame_idx))
    return found
