GenerateDropCapsules(xs_range_float(0.12, 0.13))
GenerateCollapsedPods(xs_range_float(0.066, 0.077) * 1.0)
num = chunkWidth * chunkHeight * xs_range_float(0.05, 0.07) * totalLootRarity
try_generate_specific(num, 'BioContainer', 1.0, True, ground=True, entity=True, child_index=0, circles=[(16, 3, 0.8, 0.0, True), (20, 4, 0.3, 0.0, True), (16, 0, 0.15, 0.0, True)])
num = chunkWidth * chunkHeight * xs_range_float(0.04, 0.05) * totalLootRarity
try_generate_specific(num, 'Structures/MedicalBuilding', 0.98, True, ground=True, entity=True)
num = chunkWidth * chunkHeight * xs_range_float(0.09, 0.12) * totalLootRarity
try_generate_specific(num, 'Structures/SteelBridge', 0.95, True, ground=False, entity=True)
try_generate_specific(num, 'Structures/MiniPod', 0.88, True, ground=True, entity=True, circles=[(16, 3, 0.5, 0.0, True), (20, 4, 0.2, 0.0, True)])
num = chunkWidth * chunkHeight * xs_range_float(0.03, 0.05) * totalLootRarity
try_generate_specific(num, 'Structures/WoodCross', 0.94, True, ground=True, entity=False)
num = chunkWidth * chunkHeight * xs_range_float(0.03, 0.05) * totalLootRarity
try_generate_specific(num, 'Structures/WoodHorizontal', 0.94, True, ground=True, entity=False)
GenerateLifePods(xs_range_float(0.088, 0.1))
