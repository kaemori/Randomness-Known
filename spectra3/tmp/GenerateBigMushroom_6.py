async def GenerateBigMushroom(pos):
    global xs_state
    vector = pos
    num = xs_range_int(2, 5)
    num2 = xs_range_int(15, 85)
    normalized = Vector2(math.cos(xs_value() * 6.283185307179586) * math.sqrt(xs_value()), math.sin(xs_value() * 6.283185307179586) * math.sqrt(xs_value())).normalized
    i = 0
    while i < num2:
        j = 0
        while j < num:
            k = 0
            while k < num:
                vector2 = vector + Vector2.right * j + Vector2.up * k
                SetBlockNoUpdate(Vector2Int(int(vector2.x), int(vector2.y)), 32)
                k += 1
            j += 1
        vector += normalized
        if i % 2 == 0:
            normalized += Vector2(math.cos(xs_value() * 6.283185307179586) * math.sqrt(xs_value()), math.sin(xs_value() * 6.283185307179586) * math.sqrt(xs_value())) * 0.3
            normalized.Normalize()
        i += 1
    l = 0
    while l < xs_range_int(10, 20):
        num3 = xs_range_int(4, 8)
        GenerateBlockCircle(BlockToWorldPos(pos) + Vector2.up * num3 + Vector2.right * xs_range_float(-6.0, 6.0) + Vector2.up * xs_range_float(-6.0, 6.0), num3, 33, 1.0, 1.0, False, True)
        l += 1