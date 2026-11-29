async def GenerateOres(forceTitanium=False):
    global xs_state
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
    if not forceTitanium:
        return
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