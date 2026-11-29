async def _run_terrain():
    global xs_state
    marbleMap_seed = xs_range_int(0, 2147483647)
    marbleMap = _wrap_noise(await pyglslfnl.noise(width, height, marbleMap_seed, type=pyglslfnl.CELLULAR, freq=0.007))
    i = 0
    while i < width:
        num45 = 0
        while num45 < height:
            noise3 = marbleMap[i, num45]
            if noise3 > 0.75:
                worldBlocks[i, num45] = 1
            elif noise3 > 0.5:
                worldBlocks[i, num45] = 13
            elif noise3 > 0.25:
                worldBlocks[i, num45] = 17
            elif noise3 > 0.0:
                worldBlocks[i, num45] = 18
            elif noise3 > -0.25:
                worldBlocks[i, num45] = 19
            else:
                worldBlocks[i, num45] = 30
            num45 += 1
        i += 1
    crystals = []
    possibleCrystals = ['crystalmini', 'crystalsmall', 'crystalmedium', 'crystalsmall', 'crystalmedium', 'crystalbig', 'crystalsmall', 'crystalmedium', 'crystalbig', 'crystalmedium', 'crystalbig', 'crystalmini', 'crystalsmall', 'crystalmedium', 'crystalbig', 'crystalmassive']
    i = 0
    while i < 30:
        vector = Vector2(xs_value() * width, height)
        normalized = (Vector2.down + Vector2(math.cos(xs_value() * 6.283185307179586) * math.sqrt(xs_value()), math.sin(xs_value() * 6.283185307179586) * math.sqrt(xs_value())) * 0.9).normalized
        num46 = xs_range_float(4.0, 18.0)
        SimpleBlockCircle(Vector2Int(int(vector.x), int(vector.y)), Mathf.RoundToInt(num46), 0)
        while vector.y > 0.0:
            vector2 = vector
            normalized += Vector2(math.cos(xs_value() * 6.283185307179586) * math.sqrt(xs_value()), math.sin(xs_value() * 6.283185307179586) * math.sqrt(xs_value())) * 0.75
            if normalized.y > 0.0:
                normalized.y = 0.0
            normalized.Normalize()
            num46 += xs_range_float(-2.0, 2.0)
            num46 = Mathf.Clamp(num46, 4.0, 18.0)
            vector += normalized * xs_range_float(20.0, 80.0)
            vector3 = vector - vector2
            vector3 = Vector2(0.0 - vector3.y, vector3.x).normalized
            DrawEmptyLine(Vector2Int(int(vector2.x), int(vector2.y)), Vector2Int(int(vector.x), int(vector.y)), Mathf.RoundToInt(num46 * 2.0))
            SimpleBlockCircle(Vector2Int(int(vector.x), int(vector.y)), Mathf.RoundToInt(num46), 0)
            vector4 = vector + vector3 * (num46 - 1.0)
            vector5 = vector + vector3 * (num46 + 3.0)
            vector6 = Vector2(vector4.x, vector4.y)
            DrawLine(Vector2Int(int(vector4.x), int(vector4.y)), Vector2Int(int(vector5.x), int(vector5.y)), 3, 10)
            vector4 = vector - vector3 * (num46 - 1.0)
            vector5 = vector - vector3 * (num46 + 3.0)
            vector7 = Vector2(vector4.x, vector4.y)
            DrawLine(Vector2Int(int(vector4.x), int(vector4.y)), Vector2Int(int(vector5.x), int(vector5.y)), 3, 10)
            if xs_value() < 0.5:
                DrawLine(Vector2Int(int(vector6.x), int(vector6.y)), Vector2Int(int(vector7.x), int(vector7.y)), 2, 11)
            num47 = int(Vector2.Distance(vector2, vector) * 0.15)
            num48 = 0
            while num48 < num47:
                a = BlockToWorldPos(Vector2Int(int(vector2.x), int(vector2.y)))
                b = BlockToWorldPos(Vector2Int(int(vector.x), int(vector.y)))
                num49 = -1.0 if xs_value() < 0.5 else 1.0
                pos = Vector2.Lerp(a, b, xs_value()) + vector3 * (num46 * num49)
                crystals.append(utils_create(random_choice(possibleCrystals), pos, Vector2.SignedAngle(Vector2.up, vector3 * num49) + 180.0).GetComponent(CrystalBehaviour))
                num48 += 1
        i += 1
    await GenerateOres()
    await WorldGenerateStructures()
    for item in crystals:
        item.GenerationFinished()