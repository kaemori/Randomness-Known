def DistributeMiniBarrels():
    num = chunkWidth * chunkHeight * xs_range_float(0.18, 0.2) * totalLootRarity * (1.75 if biomeDepth == 8 else 1.0)
    i = 0
    while i < num:
        vector = Vector2(xs_range_ambig(0 - int(halfWidth), halfWidth), xs_range_ambig(0 - int(halfHeight), PlayerCamera.main.body.transform.position.y - 5.0))
        if Physics2D.OverlapPoint(vector, LayerMask.GetMask('Ground')):
            i += 1
            continue
        raycastHit2D = Physics2D.Raycast(vector, Vector2.down, CHUNKSIZE, LayerMask.GetMask('Ground'))
        if raycastHit2D:
            gameObject = utils_create('minibarrel', raycastHit2D.point + Vector2.up, Quaternion.identity)
            num2 = Mathf.RoundToInt(xs_value() * xs_value() * 8.0)
            if num2 < 1:
                num2 = 1
            j = 0
            while j < num2:
                key = Liquids.Registry.ElementAt(xs_range_ambig(0, len(Liquids.Registry))).Key
                gameObject.GetComponent(WaterContainerItem).AddLiquid(key, xs_value() * 10000.0 / num2 * xs_value())
                j += 1
        i += 1
