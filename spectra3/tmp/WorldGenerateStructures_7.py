async def WorldGenerateStructures():
    global xs_state
    SetLoadingText('gencreatingstructures')
    await GenerateDropCapsules(xs_range_float(0.12, 0.13))
    GenerateCollapsedPods(xs_range_float(0.15, 0.2))
    GenerateLifePods(xs_range_float(0.088, 0.1))
    num = chunkWidth * chunkHeight * xs_range_float(0.06, 0.08) * totalLootRarity
    try_generate_specific(num, 'Structures/CratePod', 0.82, True, ground=True, entity=True, circles=[(16, 3, 0.5, 0.0, True), (20, 4, 0.2, 0.0, True)])
    try_generate_specific(num, 'Structures/MiniPod', 0.88, True, ground=True, entity=True, circles=[(16, 3, 0.5, 0.0, True), (20, 4, 0.2, 0.0, True)])
    num = chunkWidth * chunkHeight * xs_range_float(0.045, 0.05) * totalLootRarity
    try_generate_specific(num, 'Structures/SteelThing', 0.9, True, ground=True, entity=False, circles=[(16, 3, 0.5, 0.0, True), (20, 4, 0.2, 0.0, True)])
    num = chunkWidth * chunkHeight * xs_range_float(0.03, 0.05) * totalLootRarity
    try_generate_specific(num, 'Structures/WoodCross', 0.94, True, ground=True, entity=False)
    num = chunkWidth * chunkHeight * xs_range_float(0.03, 0.05) * totalLootRarity
    try_generate_specific(num, 'Structures/WoodHorizontal', 0.94, True, ground=True, entity=False)
    num = chunkWidth * chunkHeight * xs_range_float(0.05, 0.07) * totalLootRarity
    try_generate_specific(num, 'BioContainer', 1.0, True, ground=True, entity=True, child_index=0, circles=[(16, 3, 0.8, 0.0, True), (20, 4, 0.3, 0.0, True), (16, 0, 0.15, 0.0, True)])
    num = chunkWidth * chunkHeight * xs_range_float(0.09, 0.12) * totalLootRarity
    try_generate_specific(num, 'Structures/SteelBridge', 0.85, True, ground=False, entity=True)
    num = chunkWidth * chunkHeight * xs_range_float(0.07, 0.1)
    try_generate_specific(num, 'Structures/LongCorridor', 0.95, True, ground=False, entity=True)
    GenerateObjectAtPos(Vector2Int(int(halfWidth), int(height - 30)), Resources.Load(GameObject, 'Structures/CrystalSpawnPlatform').GetComponent(Tilemap), 1.0, True)
    GenerateEntityAtPos(BlockToWorldPos(Vector2Int(int(halfWidth), int(height - 30))), Resources.Load(GameObject, 'Structures/CrystalSpawnPlatform'))