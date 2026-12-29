import unittest
from unittest.mock import patch

from qqr.reward_models.arena.swiss import SwissSystemGroupRewardModel


class SwissRewardTest(unittest.IsolatedAsyncioTestCase):
    async def test_pairing_shuffle_does_not_swap_winner_and_loser(self):
        async def judge(prediction, reference, query):
            return {"prediction": prediction[0]["score"], "reference": reference[0]["score"]}

        arena = SwissSystemGroupRewardModel(judge)
        predictions = [[{"score": 1}], [{"score": 0}]]
        with patch("qqr.reward_models.arena.swiss.random.shuffle", side_effect=list.reverse):
            rewards = await arena.compute(predictions, query="compare")
        self.assertGreater(rewards[0], rewards[1])
