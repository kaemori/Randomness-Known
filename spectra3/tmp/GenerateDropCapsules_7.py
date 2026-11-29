async def GenerateDropCapsules(amt):
    global xs_state
    num = chunkWidth * chunkHeight * amt * totalLootRarity
    i = 0
    while i < num:
        vector = Vector2(xs_range_ambig(0 - int(halfWidth), halfWidth), xs_range_ambig(0 - int(halfWidth), halfWidth))
        raycastHit2D = Physics2D.Raycast(vector, Vector2.down, 400.0, LayerMask.GetMask('Ground'))
        if raycastHit2D:
            vector = raycastHit2D.point
        utils_create('dropcapsule', vector, xs_range_float(0.0, 360.0)).GetComponent(AudioSource).pitch = xs_range_float(0.9, 1.1)
        GenerateBlockCircle(vector, 32, 3, 0.7, 0.0)
        GenerateBlockCircle(vector, 30, 6, 0.04, 0.04)
        GenerateBlockCircle(vector, 4, 0, 1.0, 0.9)
        i += 1