"""Unit tests for score_reader. No SAM install is required."""

from __future__ import annotations

import unittest

from score_reader import SAM2_COMMIT, SP5LayoutError, check_state_layout, read_frame_scores


class FakeTensor:
    def __init__(self, value, shape):
        self.value = value
        self.shape = tuple(shape)
        self.writes = 0

    def detach(self):
        return self

    def float(self):
        return self

    def reshape(self, *args):
        return self

    def numel(self):
        count = 1
        for size in self.shape:
            count *= int(size)
        return count

    def item(self):
        if self.numel() != 1:
            raise RuntimeError("item() on more than one value")
        return self.value


def _state(score, frame_idx=0, where="cond"):
    tensor = FakeTensor(score, (1, 1))
    cond = {}
    non = {}
    bucket = cond if where == "cond" else non
    bucket[frame_idx] = {"object_score_logits": tensor}
    return {
        "output_dict_per_obj": {
            0: {"cond_frame_outputs": cond, "non_cond_frame_outputs": non}
        },
        "obj_idx_to_id": {0: 1},
    }, tensor


class ScoreReaderTest(unittest.TestCase):
    def test_reads_conditioning_frame(self):
        state, tensor = _state(4.5, frame_idx=0, where="cond")
        check_state_layout(state)
        self.assertEqual(read_frame_scores(state, 0), {1: 4.5})
        self.assertEqual(tensor.value, 4.5)

    def test_reads_non_conditioning_frame(self):
        state, _tensor = _state(-2.0, frame_idx=7, where="non")
        self.assertEqual(read_frame_scores(state, 7), {1: -2.0})

    def test_prefers_conditioning_output(self):
        state, _tensor = _state(3.0, frame_idx=1, where="cond")
        state["output_dict_per_obj"][0]["non_cond_frame_outputs"][1] = {
            "object_score_logits": FakeTensor(9.0, (1, 1))
        }
        self.assertEqual(read_frame_scores(state, 1), {1: 3.0})

    def test_missing_frame_is_none(self):
        state, _tensor = _state(1.0, frame_idx=0, where="cond")
        self.assertEqual(read_frame_scores(state, 4), {1: None})

    def test_missing_key_names_the_key_and_the_commit(self):
        state, _tensor = _state(1.0)
        del state["output_dict_per_obj"]
        with self.assertRaises(SP5LayoutError) as caught:
            check_state_layout(state)
        text = str(caught.exception)
        self.assertIn("output_dict_per_obj", text)
        self.assertIn(SAM2_COMMIT, text)

    def test_missing_output_bucket_names_the_key(self):
        state, _tensor = _state(1.0)
        del state["output_dict_per_obj"][0]["non_cond_frame_outputs"]
        with self.assertRaises(SP5LayoutError) as caught:
            check_state_layout(state)
        self.assertIn("non_cond_frame_outputs", str(caught.exception))
        self.assertIn(SAM2_COMMIT, str(caught.exception))

    def test_more_than_one_value_names_the_shape(self):
        state, _tensor = _state(1.0)
        state["output_dict_per_obj"][0]["cond_frame_outputs"][0] = {
            "object_score_logits": FakeTensor(1.0, (1, 3))
        }
        with self.assertRaises(SP5LayoutError) as caught:
            read_frame_scores(state, 0)
        text = str(caught.exception)
        self.assertIn("(1, 3)", text)
        self.assertIn("more than one value", text)
        self.assertIn(SAM2_COMMIT, text)

    def test_two_tracks_map_obj_idx_to_obj_id(self):
        state, _tensor = _state(1.25)
        state["output_dict_per_obj"][1] = {
            "cond_frame_outputs": {
                0: {"object_score_logits": FakeTensor(-0.5, (1,))}
            },
            "non_cond_frame_outputs": {},
        }
        state["obj_idx_to_id"][1] = 2
        self.assertEqual(read_frame_scores(state, 0), {1: 1.25, 2: -0.5})


if __name__ == "__main__":
    unittest.main()
