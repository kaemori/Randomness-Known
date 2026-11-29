async def WorldGenerateStructures():
    global xs_state
    SetLoadingText('gencreatingstructures')
    if biomeOverride == None:
        await GenerateDropCapsules(xs_range_float(0.12, 0.13))
        GenerateCollapsedPods(xs_range_float(0.055, 0.066))
        num = None
        num = chunkWidth * chunkHeight * xs_range_float(0.06, 0.08) * totalLootRarity
        try_generate_specific(num, 'Structures/CratePod', 0.82, True, ground=True, entity=True, circles=[(16, 3, 0.5, 0.0, True), (20, 4, 0.2, 0.0, True)])
        try_generate_specific(num, 'Structures/MiniPod', 0.88, True, ground=True, entity=True, circles=[(16, 3, 0.5, 0.0, True), (20, 4, 0.2, 0.0, True)])
        num = chunkWidth * chunkHeight * xs_range_float(0.045, 0.05) * totalLootRarity
        try_generate_specific(num, 'Structures/SteelThing', 0.9, True, ground=True, entity=False, circles=[(16, 3, 0.5, 0.0, True), (20, 4, 0.2, 0.0, True)])
        num = chunkWidth * chunkHeight * xs_range_float(0.03, 0.05) * totalLootRarity
        try_generate_specific(num, 'Structures/WoodCross', 0.94, True, ground=True, entity=False)
        num = chunkWidth * chunkHeight * xs_range_float(0.03, 0.05) * totalLootRarity
        try_generate_specific(num, 'Structures/WoodHorizontal', 0.94, True, ground=True, entity=False)
        GenerateLifePods(xs_range_float(0.088, 0.1))