import asyncio
from unittest.mock import AsyncMock

import pytest

from qqr.reward_models.arena.anchor import AnchorBasedRankingGroupRewardModel
from qqr.reward_models.arena.double_elimination import DoubleEliminationGroupRewardModel
from qqr.reward_models.arena.round_robin import RoundRobinGroupRewardModel
from qqr.reward_models.arena.single_elimination import SingleEliminationGroupRewardModel
from qqr.reward_models.arena.swiss import SwissSystemGroupRewardModel


@pytest.mark.parametrize("model", [
    AnchorBasedRankingGroupRewardModel,
    DoubleEliminationGroupRewardModel,
    RoundRobinGroupRewardModel,
    SingleEliminationGroupRewardModel,
    SwissSystemGroupRewardModel,
])
@pytest.mark.parametrize("size", [0, 1])
def test_no_pair_returns_neutral_rewards_without_judging(model, size):
    judge = AsyncMock()
    rewards = asyncio.run(model(judge).compute([[] for _ in range(size)], query="q"))
    assert rewards == [0.0] * size
    judge.assert_not_called()
