import asyncio
import json
import unittest
from types import SimpleNamespace

import numpy as np

from csharpshims.generation import (
    Environment,
    _ChunkUpdated,
    _ComponentType,
    _Physics2D,
    _PrefabReference,
    utils_create,
)
from csharpshims.unity_random import splitmix64
from csharpshims.vectors import Vector2


class _PlacementEnvironment(Environment):
    def __init__(self, seed):
        self.width = self.height = 64
        self.halfWidth = self.halfHeight = 32
        self.chunkWidth = self.chunkHeight = 1
        self.CHUNKSIZE = 64
        self.biomeDepth = 0
        self.worldBlocks = np.zeros((64, 64), dtype=np.uint16)
        self.worldBlocks[:, 32] = 2
        self.world_entities = []
        self.bodypos = Vector2.zero
        self.xs_state = splitmix64(seed)
        self._package = {
            "structures": {
                "plant": {
                    "entities": [
                        {
                            "assetpath": "plant",
                            "is_direct_child": True,
                            "position": {"x": 0.0, "y": 0.0},
                            "scale": {"x": 1.0, "y": 1.0, "z": 1.0},
                            "rotation_deg": 0.0,
                            "require_ground": True,
                        }
                    ]
                }
            }
        }
        self.BuildingEntity = _ComponentType("BuildingEntity")
        self.ChunkUpdated = _ChunkUpdated(self)
        self.WorldToBlockPos = lambda pos: Vector2(
            int(pos.x + self.halfWidth),
            int(pos.y + self.halfHeight),
        )


class EntityPlacementTests(unittest.TestCase):
    def _physics(self, blocks=None):
        env = SimpleNamespace(
            width=8,
            height=8,
            halfWidth=4,
            halfHeight=4,
            worldBlocks=np.zeros((8, 8), dtype=np.uint16)
            if blocks is None
            else blocks,
        )
        return env, _Physics2D(env)

    def test_axis_aligned_raycast_and_linecast_return_cell_boundary(self):
        blocks = np.zeros((8, 8), dtype=np.uint16)
        blocks[4, 6] = 2
        blocks[6, 4] = 3
        _env, physics = self._physics(blocks)

        upward_hit = physics.Raycast(Vector2(0, 0), Vector2.up, 10)
        rightward_hit = physics.Linecast(Vector2(0, 0), Vector2(3, 0))

        self.assertTrue(upward_hit)
        self.assertEqual((upward_hit.point.x, upward_hit.point.y), (0.0, 2.0))
        self.assertTrue(rightward_hit)
        self.assertEqual((rightward_hit.point.x, rightward_hit.point.y), (2.0, 0.0))

    def test_existing_downward_raycast_keeps_legacy_cell_center(self):
        blocks = np.zeros((8, 8), dtype=np.uint16)
        blocks[4, 2] = 2
        env, _physics = self._physics(blocks)

        hit = _Physics2D(env, legacy_down=True).Raycast(
            Vector2(0, 0), Vector2.down, 10
        )

        self.assertTrue(hit)
        self.assertEqual((hit.point.x, hit.point.y), (0.0, -2.0))

    def test_non_axis_aligned_raycast_uses_grid_traversal_from_fractional_origin(self):
        blocks = np.zeros((8, 8), dtype=np.uint16)
        blocks[2, 2] = 2
        _env, physics = self._physics(blocks)

        hit = physics.Raycast(Vector2(-3.5, -3.5), Vector2(1, 1), 10)
        short_hit = physics.Raycast(Vector2(-3.5, -3.5), Vector2(1, 1), 0.1)

        self.assertTrue(hit)
        self.assertAlmostEqual(hit.point.x, -2.0)
        self.assertAlmostEqual(hit.point.y, -2.0)
        self.assertFalse(short_hit)
        self.assertEqual((short_hit.point.x, short_hit.point.y), (0.0, 0.0))

    def test_overlap_point_uses_solid_tile_ids(self):
        blocks = np.zeros((8, 8), dtype=np.uint16)
        blocks[4, 4] = 43
        blocks[5, 4] = 2
        _env, physics = self._physics(blocks)

        self.assertFalse(physics.OverlapPoint(Vector2(0, 0)))
        self.assertTrue(physics.OverlapPoint(Vector2(1, 0)))

    def test_distribution_is_seeded_without_component_nbt(self):
        first_env = _PlacementEnvironment("entities")
        second_env = _PlacementEnvironment("entities")
        prefab = _PrefabReference("plant", env=first_env)
        check_ground = lambda _position: True

        for env in (first_env, second_env):
            env.DistributeEntities(
                prefab if env is first_env else _PrefabReference("plant", env=env),
                24.0,
                24.0,
                1.0,
                10.0,
                0.5,
                False,
                True,
                check_ground,
            )

        first = [entity.to_dict() for entity in first_env.world_entities]
        second = [entity.to_dict() for entity in second_env.world_entities]
        self.assertTrue(first)
        self.assertEqual(first, second)
        for entity in first:
            self.assertNotIn("nbt", entity)
            self.assertEqual(len(entity["transform"]["scale"]), 3)

    def test_crystal_nbt_is_kept_only_at_biome_depth_seven(self):
        retained_env = _PlacementEnvironment("crystal-nbt")
        retained_env.biomeDepth = 7
        retained_env.worldBlocks[32, 30] = 2
        crystal = utils_create(
            retained_env, "crystalsmall", Vector2.zero
        )
        crystal.GenerationFinished()
        retained_entity = retained_env.world_entities[0].to_dict()

        discarded_env = _PlacementEnvironment("crystal-nbt")
        discarded_env.biomeDepth = 6
        discarded_env.worldBlocks[32, 30] = 2
        crystal = utils_create(
            discarded_env, "crystalsmall", Vector2.zero
        )
        crystal.GenerationFinished()
        discarded_entity = discarded_env.world_entities[0].to_dict()

        self.assertIn("nbt", retained_entity)
        self.assertEqual(
            set(retained_entity["nbt"]),
            {"scale", "color", "lightIntensity", "effects"},
        )
        self.assertNotIn("nbt", discarded_entity)
        json.dumps(retained_entity)
        json.dumps(discarded_entity)

    def test_utils_create_accepts_custom_nbt(self):
        env = _PlacementEnvironment("custom-nbt")
        nbt = {"custom": {"value": 3}}

        utils_create(env, "customasset", Vector2.zero, nbt=nbt)

        entity = env.world_entities[0]
        self.assertEqual(entity.nbt, nbt)
        self.assertIsNot(entity.nbt, nbt)
        self.assertEqual(entity.to_dict()["nbt"], nbt)

    def test_direct_stalactites_are_offset_down_and_left(self):
        env = _PlacementEnvironment("stalactite-offset")

        for assetpath in ("stalactite", "icestalactite"):
            instance = utils_create(env, assetpath, Vector2(5.0, 7.0))
            self.assertEqual(instance.transform.position.x, 4.0)
            self.assertEqual(instance.transform.position.y, 6.0)

        other = utils_create(env, "stalagmite", Vector2(5.0, 7.0))
        self.assertEqual(other.transform.position.x, 5.0)
        self.assertEqual(other.transform.position.y, 7.0)

    def test_building_entities_are_offset_down_and_left(self):
        building_env = _PlacementEnvironment("building-offset")
        plain_env = _PlacementEnvironment("building-offset")
        plain_env._package["structures"]["plant"] = {}

        for env in (building_env, plain_env):
            env.DistributeEntities(
                _PrefabReference("plant", env=env),
                24.0,
                24.0,
                check_func=lambda _position: True,
            )

        building_positions = [entity.position for entity in building_env.world_entities]
        plain_positions = [entity.position for entity in plain_env.world_entities]
        self.assertEqual(len(building_positions), len(plain_positions))
        self.assertTrue(building_positions)
        for building, plain in zip(building_positions, plain_positions):
            self.assertAlmostEqual(building[0], plain[0] - 1.0)
            self.assertAlmostEqual(building[1], plain[1] - 1.0)

    def test_distribution_rejects_failed_placement_delegate(self):
        env = _PlacementEnvironment("rejected")
        env.DistributeEntities(
            _PrefabReference("plant", env=env),
            32.0,
            32.0,
            check_func=lambda _position: False,
        )

        self.assertEqual(env.world_entities, [])

    def test_world_place_entities_delegates_to_packaged_coroutine(self):
        env = _PlacementEnvironment("packaged-entities")
        env.as_dict = {}

        async def place_packaged_entities():
            env.xs_state[0] += 1
            return "placed"

        env._packaged_world_place_entities = place_packaged_entities

        result = asyncio.run(env.WorldPlaceEntities())

        self.assertEqual(result, "placed")
        self.assertEqual(env.as_dict["xs_state"], tuple(env.xs_state))


if __name__ == "__main__":
    unittest.main()
