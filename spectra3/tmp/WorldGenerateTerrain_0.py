async def _run_terrain():
    global xs_state
    caveNoise_seed = xs_range_int(0, 2147483647)
    dirtPerlinNoise_seed = xs_range_int(0, 2147483647)
    dirtPerlinNoise = _wrap_noise(await pyglslfnl.noise(width, height, dirtPerlinNoise_seed, type=pyglslfnl.PERLIN, fractal=pyglslfnl.FBM, octaves=7, freq=0.035))
    frequencyMap_seed = xs_range_int(0, 2147483647)
    frequencyMap = _wrap_noise(await pyglslfnl.noise(width, height, frequencyMap_seed, type=pyglslfnl.PERLIN, freq=0.00037))
    biomeMap_seed = xs_range_int(0, 2147483647)
    biomeMap = _wrap_noise(await pyglslfnl.noise(width, height, biomeMap_seed, type=pyglslfnl.CELLULAR, freq=0.04, jitter=1.0, fractal=pyglslfnl.RIDGED, lacunarity=1.5))
    i = 0
    caveNoise = _wrap_noise(await pyglslfnl.noise(width, height, caveNoise_seed, type=pyglslfnl.CELLULAR, octaves=3, fractal=pyglslfnl.FBM, lacunarity=1.5, freq=0.06 + frequencyMap * 0.01))
    while i < width:
        k = 0
        while k < height:
            worldBlocks[i, k] = 1 if caveNoise[i, k] > -0.715 else 0
            noise = dirtPerlinNoise[i, k]
            if worldBlocks[i, k] > 0 and noise < -0.1:
                worldBlocks[i, k] = 16 if noise < -0.33 else 2
            if worldBlocks[i, k] > 0 and xs_range_float(0.0, 1.0) > 0.99:
                worldBlocks[i, k] = xs_range_int(1, 5)
            if biomeMap[i, k] > 0.1:
                worldBlocks[i, k] = xs_range_int(3, 5)
            if worldBlocks[i, k] > 0 and biomeMap[i, k] < -0.8:
                worldBlocks[i, k] = 15
            k += 1
        i += 1
    await GenerateOres()
    _ = chunkWidth * chunkHeight * xs_range_float(0.35, 0.5)
    num2 = chunkWidth * chunkHeight * xs_range_float(0.35, 0.4)
    num8 = 0
    while num8 < num2:
        vector2Int3 = Vector2Int(xs_range_int(0, int(width)), xs_range_int(0, int(height)))
        num9 = xs_range_int(6, 48)
        num10 = 0
        while num10 < num9:
            num11 = 0
            while num11 < 2:
                if vector2Int3.x + num10 < width and vector2Int3.y + num11 < height:
                    worldBlocks[num10 + vector2Int3.x, num11 + vector2Int3.y] = 11
                num11 += 1
            num10 += 1
        num8 += 1
    num2 = chunkWidth * chunkHeight * xs_range_float(0.35, 0.4)
    num12 = 0
    while num12 < num2:
        vector2Int4 = Vector2Int(xs_range_int(0, int(width)), xs_range_int(0, int(height)))
        num13 = xs_range_int(6, 48)
        num14 = 0
        while num14 < num13:
            num15 = 0
            while num15 < 2:
                if vector2Int4.x + num15 < width and vector2Int4.y + num14 < height:
                    worldBlocks[num15 + vector2Int4.x, num14 + vector2Int4.y] = 11
                num15 += 1
            num14 += 1
        num12 += 1
    await WorldGenerateStructures()
    PlaceLiquids(128.0, 1, 32)
    return
    PlaceLiquids(10.0, 1, 400)
    PlaceLiquids(18.0, 2, 128)