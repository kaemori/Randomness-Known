async def WorldGenerateStructures():
    global xs_state
    SetLoadingText('gencreatingstructures')
    num = chunkWidth * chunkHeight * xs_range_float(0.9, 1.1)
    num30 = 0
    while num30 < num:
        raycastHit2D24 = Physics2D.Raycast(Vector2(xs_range_ambig(0 - int(halfWidth), halfWidth), xs_range_ambig(0 - int(halfHeight), halfHeight)), Vector2.down, CHUNKSIZE, LayerMask.GetMask('Ground'))
        if raycastHit2D24:
            await GenerateBigMushroom(WorldToBlockPos(raycastHit2D24.point))
        num30 += 1
    await GenerateDropCapsules(xs_range_float(0.12, 0.13))
    GenerateCollapsedPods(xs_range_float(0.055, 0.066))
    num = chunkWidth * chunkHeight * xs_range_float(0.05, 0.07) * totalLootRarity
    try_generate_specific(num, 'BioContainer', 1.0, True, ground=True, entity=True, child_index=0, circles=[(16, 3, 0.8, 0.0, True), (20, 4, 0.3, 0.0, True), (16, 0, 0.15, 0.0, True)])
    num = chunkWidth * chunkHeight * xs_range_float(0.09, 0.12) * totalLootRarity
    try_generate_specific(num, 'Structures/SteelBridge', 0.85, True, ground=False, entity=True)
    try_generate_specific(num, 'Structures/MiniPod', 0.88, True, ground=True, entity=True, circles=[(16, 3, 0.5, 0.0, True), (20, 4, 0.2, 0.0, True)])
    num = chunkWidth * chunkHeight * xs_range_float(0.03, 0.05) * totalLootRarity
    try_generate_specific(num, 'Structures/WoodCross', 0.94, True, ground=True, entity=False)
    num = chunkWidth * chunkHeight * xs_range_float(0.03, 0.05) * totalLootRarity
    try_generate_specific(num, 'Structures/WoodHorizontal', 0.94, True, ground=True, entity=False)
    GenerateLifePods(xs_range_float(0.088, 0.1))