async def GenerateTree(pos):
    global xs_state
    num = xs_range_int(12, 60)
    num2 = xs_range_int(1, 9)
    i = 0
    while i < num:
        if xs_value() < 0.17:
            num2 += 1 if not xs_value() < 0.5 else -1
        if xs_value() < 0.5:
            pos.x += 1 if not xs_value() < 0.5 else -1
        if pos.x < 0:
            pos.x = 0
        if num2 < 1:
            num2 = 1
        if num2 > 11:
            num2 = 9
        j = 0
        while j < num2:
            if pos.x + j < width - 1 and pos.y < height - 1:
                worldBlocks[pos.x + j, pos.y] = 24
                if num2 > 2 and j == Mathf.FloorToInt(num2 / 2.0) or (num2 > 3 and j == Mathf.CeilToInt(num2 / 2.0)):
                    worldBlocks[pos.x + j, pos.y] = 0
                    FluidManager.main.fluid[pos.x + j, pos.y] = 4
            j += 1
        if xs_value() < 0.95:
            pos.y += 1
        i += 1
    k = 0
    while k < xs_range_int(10, 20):
        num3 = xs_range_int(4, 8)
        GenerateBlockCircle(BlockToWorldPos(pos) + Vector2.up * num3 + Vector2.right * xs_range_float(-10.0, 10.0) + Vector2.up * xs_range_float(-10.0, 10.0), num3, 25, 0.9, 0.5, False, True)
        k += 1