if (isMercRun or not xs_value() > 0.25) and (((((biomeDepth == 1 or biomeDepth == 2) or biomeDepth == 3) or biomeDepth == 4) or biomeDepth == 6) or biomeDepth == 8):
    vector = Vector2(xs_range_ambig((0 - int(halfHeight)) * 0.66, halfWidth * 0.66), xs_range_ambig((0 - int(halfHeight)) * 0.66, halfHeight * 0.66))
    pos = WorldToBlockPos(vector)
    GenerateObjectAtPos(pos, Resources.Load(GameObject, 'Structures/ChipSite').GetComponent(Tilemap), 0.75, True)
    gameObject = utils_create('regenerationchip' if biomeDepth == 1 else 'capacitorchip' if biomeDepth == 2 else 'swapchip' if biomeDepth == 3 else 'rejuvenationchip' if biomeDepth == 4 else 'aichip' if biomeDepth == 6 else 'kineticchip' if biomeDepth == 8 else 'plushie', vector, 0.0)
    gameObject.AddComponent(ItemLock)
    chip = gameObject.transform
    if isMercRun:
        PlayerCamera.main.SetChipIndicatorPos(vector)
exit()
