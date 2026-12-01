marbleMap_seed = xs_range_int(0, 2147483647)
biomeMap2_seed = xs_range_int(0, 2147483647)
biomeMap2 = pyglslfnl.noise(width, height, biomeMap2_seed, freq=0.02)
i = 0
marbleMap = pyglslfnl.noise(width, height, marbleMap_seed, type=pyglslfnl.VALUE, fractal=pyglslfnl.RIDGED, octaves=3, lacunarity=2.29, gain=4.0, weighted=1.2, freq=0.0189 - np.broadcast_to(np.arange(height)[None, :], (width, height)) / height * 0.002)
while i < width:
    num31 = 0
    while num31 < height:
        num32 = marbleMap[i, num31] + xs_range_float(-0.1, 0.1)
        if num32 > 0.15 and num32 < 0.25:
            if num31 / height < 0.15:
                num33 = (0.15 - num31 / height) * 15.0
                worldBlocks[i, num31] = 26 if xs_value() < num33 else 23
            else:
                worldBlocks[i, num31] = 23
        elif num32 >= 0.25 and num32 < 0.45:
            worldBlocks[i, num31] = 16
        elif num32 >= 0.45 and num32 < 0.66:
            worldBlocks[i, num31] = 15
        elif num32 >= 0.66:
            worldBlocks[i, num31] = 19
        if biomeMap2[i, num31] < -0.735:
            worldBlocks[i, num31] = 0
        num31 += 1
    tileCounter += 1
    if tileCounter > 100:
        tileCounter = 0
    i += 1

# OreGen start
runSettingFloat = GetRunSettingFloat('oreamount')
num = Mathf.RoundToInt(int(int(chunkWidth * chunkHeight) / 2) * runSettingFloat)
while num > 0:
    vector2Int = Vector2Int(int(xs_range_ambig(0.0, width)), int(xs_range_ambig(0.0, height)))
    num2 = xs_range_int(1, 26)
    while num2 > 0:
        if (((vector2Int.x > 0 and vector2Int.x < width - 1) and vector2Int.y > 0) and vector2Int.y < height - 1) and worldBlocks[vector2Int.x, vector2Int.y] > 0:
            worldBlocks[vector2Int.x, vector2Int.y] = 34
        vector2Int += Vector2Int((1 if xs_value() > 0.5 else -1) if xs_value() > 0.5 else 0, (1 if xs_value() > 0.5 else -1) if xs_value() > 0.5 else 0)
        num2 -= 1
    num -= 1
if biomeDepth < 4 and (not forceTitanium):
    exit()
num3 = 0
num4 = Mathf.RoundToInt(1024.0 / Mathf.Clamp(runSettingFloat, 0.01, 999.0))
i = 0
while i < width:
    j = 0
    while j < height:
        num3 += 1
        if num3 > num4 and xs_value() < 0.001:
            if worldBlocks[i, j] > 0:
                worldBlocks[i, j] = 35
            num3 = 0
        j += 1
    i += 1
# OreGen end

UpdateWorld()
WorldGenerateStructures()
PlaceLiquids(30.0, 1, 128)
PlaceLiquids(10.0, 2, 50)
