async def _run_terrain():
    global xs_state
    caveNoise_seed = xs_range_int(0, 2147483647)
    caveNoise = _wrap_noise(await pyglslfnl.noise(width, height, caveNoise_seed, type=pyglslfnl.CELLULAR, freq=0.03, jitter=2.0, fractal=pyglslfnl.PINGPONG))
    toxicNoise_seed = xs_range_int(0, 2147483647)
    toxicNoise = _wrap_noise(await pyglslfnl.noise(width, height, toxicNoise_seed, freq=0.03, fractal=pyglslfnl.PINGPONG))
    marbleMap_seed = xs_range_int(0, 2147483647)
    marbleMap = _wrap_noise(await pyglslfnl.noise(width, height, marbleMap_seed, type=pyglslfnl.CELLULAR, freq=0.045, jitter=1.0, fractal=pyglslfnl.RIDGED, lacunarity=1.5))
    i = 0
    while i < width:
        num35 = 0
        while num35 < height:
            if caveNoise[i, num35] < -0.4:
                num36 = 30
                if num35 / height > 0.9 and xs_value() < _remap(num35 / height, 0.9, 1.0, 0.0, 1.0):
                    num36 = 27
                worldBlocks[i, num35] = 31 if toxicNoise[i, num35] > 0.35 else num36
            if marbleMap[i, num35] > 0.1:
                worldBlocks[i, num35] = xs_range_int(3, 5)
            if worldBlocks[i, num35] > 0 and marbleMap[i, num35] < -0.8:
                worldBlocks[i, num35] = 15
            num35 += 1
        i += 1
    await GenerateOres()
    num2 = chunkWidth * chunkHeight * xs_range_float(0.35, 0.4)
    num37 = 0
    while num37 < num2:
        vector2Int8 = Vector2Int(xs_range_int(0, int(width)), xs_range_int(0, int(height)))
        num38 = xs_range_int(6, 48)
        num39 = 0
        while num39 < num38:
            num40 = 0
            while num40 < 2:
                if vector2Int8.x + num39 < width and vector2Int8.y + num40 < height:
                    worldBlocks[num39 + vector2Int8.x, num40 + vector2Int8.y] = 11
                num40 += 1
            num39 += 1
        num37 += 1
    num2 = chunkWidth * chunkHeight * xs_range_float(0.35, 0.4)
    num41 = 0
    while num41 < num2:
        vector2Int9 = Vector2Int(xs_range_int(0, int(width)), xs_range_int(0, int(height)))
        num42 = xs_range_int(6, 48)
        num43 = 0
        while num43 < num42:
            num44 = 0
            while num44 < 2:
                if vector2Int9.x + num44 < width and vector2Int9.y + num43 < height:
                    worldBlocks[num44 + vector2Int9.x, num43 + vector2Int9.y] = 11
                num44 += 1
            num43 += 1
        num41 += 1
    await WorldGenerateStructures()
    PlaceLiquids(25.0, 1, 600)
    PlaceLiquids(20.0, 2, 150)