import asyncio
import json
from pathlib import Path

import numpy as np
import pygame

BACKGROUND = (25, 25, 35)
FLUID_COLOR = (34, 51, 85)
STATUS_BACKGROUND = (20, 20, 30)
TILE_SIZE = 8
DETAIL_THRESHOLD = 4.0
ICON_CACHE_LIMIT = 512
ASSET_ROOT = Path("/home/pyodide/terrain-assets")
if not ASSET_ROOT.exists():
    ASSET_ROOT = Path(__file__).resolve().parents[1] / "terrain-assets"


class TerrainRenderer:
    def __init__(self, window_size=(400, 300)):
        pygame.init()
        self.screen = pygame.display.set_mode(window_size)
        pygame.display.set_caption("Spectra 3 Terrain")
        self._entities_below = True
        self._force_draw_detail = False
        self.font = pygame.font.Font(None, 18)
        self.world = None
        self.blocks = None
        self.entities = []
        self.debug_crosses = []
        self.zoom = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.drag_start = None
        self.cursor_position = None
        self.cursor_block = None
        self.hovered_entity = None
        self.search_mode = False
        self.search_text = ""
        self.search_positions = np.empty((0, 2), dtype=np.intp)
        self.search_cache_id = None
        self.highlight_all = False
        self.running = True
        self.blockinfo, self.tile_atlas, self.color_lut = self._load_assets()
        self.entity_images = self._load_entity_images()
        self.icon_cache = {}

    def _load_assets(self):
        manifest_path = ASSET_ROOT / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            block_names = manifest.get("blocks", [])
        else:
            block_names = []

        blockinfo = {0: "air"}
        atlas = np.zeros((43, TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
        for block_id, name in enumerate(block_names, start=1):
            blockinfo[block_id] = name
            image_path = ASSET_ROOT / f"{name}.png"
            if not image_path.exists():
                atlas[block_id] = self._fallback_tile(block_id)
                continue
            image = pygame.image.load(str(image_path)).convert_alpha()
            image = self._tile_crop(image)
            image = pygame.transform.smoothscale(image, (TILE_SIZE, TILE_SIZE))
            tile = pygame.Surface((TILE_SIZE, TILE_SIZE), pygame.SRCALPHA)
            tile.fill((*BACKGROUND, 255))
            tile.blit(image, (0, 0))
            atlas[block_id] = pygame.surfarray.array3d(tile)

        for block_id in range(1, len(block_names) + 1):
            if not blockinfo.get(block_id):
                blockinfo[block_id] = f"unknown({block_id})"
        colors = np.mean(atlas, axis=(1, 2)).astype(np.uint8)
        return blockinfo, atlas, colors

    @staticmethod
    def _fallback_tile(block_id):
        color = (
            62 + block_id * 47 % 112,
            66 + block_id * 29 % 106,
            58 + block_id * 17 % 88,
        )
        return np.full((TILE_SIZE, TILE_SIZE, 3), color, dtype=np.uint8)

    @staticmethod
    def _tile_crop(image):
        width, height = image.get_size()
        if width < TILE_SIZE or height < TILE_SIZE:
            return image

        alpha = pygame.surfarray.array_alpha(image)
        transparent = (alpha == 0).astype(np.int32)
        integral = np.pad(transparent, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        best = (0, 0)
        best_count = TILE_SIZE * TILE_SIZE + 1
        perfect = []
        for top in range(height - TILE_SIZE + 1):
            for left in range(width - TILE_SIZE, -1, -1):
                right, bottom = left + TILE_SIZE, top + TILE_SIZE
                count = (
                    integral[right, bottom]
                    - integral[left, bottom]
                    - integral[right, top]
                    + integral[left, top]
                )
                if count < best_count:
                    best_count = count
                    best = (left, top)
                if count == 0:
                    perfect.append((left, top))
        if perfect:
            best = next(
                (point for point in perfect if point[0] == point[1]), perfect[0]
            )
        return image.subsurface((*best, TILE_SIZE, TILE_SIZE)).copy()

    def _load_entity_images(self):
        manifest_path = ASSET_ROOT / "manifest.json"
        if not manifest_path.exists():
            return {}
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        image_dir = ASSET_ROOT / "entities"
        images = {}
        for name in manifest.get("entities", []):
            image_path = image_dir / f"{name}.png"
            if image_path.exists():
                images[name.lower()] = pygame.image.load(
                    str(image_path)
                ).convert_alpha()
        return images

    def set_world(self, world):
        self.world = world
        self.blocks = np.asarray(world.world_blocks)
        self.entities = getattr(world, "world_entities", []) or []
        self.debug_crosses = getattr(world, "debug_crosses", []) or []
        self.search_text = ""
        self.search_positions = np.empty((0, 2), dtype=np.intp)
        self.search_cache_id = None
        self.fit_to_window()

    def fit_to_window(self):
        if self.blocks is None:
            return
        screen_width, screen_height = self.screen.get_size()
        world_width, world_height = self.blocks.shape
        self.zoom = max(
            min(screen_width / world_width, screen_height / world_height), 1 / 64
        )
        self.offset_x = (world_width - screen_width / self.zoom) / 2
        self.offset_y = (world_height - screen_height / self.zoom) / 2

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            self._handle_key(event)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            self.cursor_position = event.pos
            if event.button == 1:
                self.drag_start = (event.pos, self.offset_x, self.offset_y)
            elif event.button == 4:
                self.zoom_at(event.pos, 1.25)
            elif event.button == 5:
                self.zoom_at(event.pos, 1 / 1.25)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.drag_start = None
        elif event.type == pygame.MOUSEMOTION:
            self.cursor_position = event.pos
            if self.drag_start is not None:
                start, start_x, start_y = self.drag_start
                self.offset_x = start_x - (event.pos[0] - start[0]) / self.zoom
                self.offset_y = start_y + (event.pos[1] - start[1]) / self.zoom
            self._update_cursor_block()
        elif event.type == pygame.MOUSEWHEEL:
            position = getattr(event, "pos", None) or pygame.mouse.get_pos()
            self.cursor_position = position
            self.zoom_at(position, 1.25**event.y)

    def _handle_key(self, event):
        if event.key == pygame.K_r:
            self.fit_to_window()
        elif event.key == pygame.K_q:
            self._force_draw_detail = not self._force_draw_detail
        elif event.key == pygame.K_e:
            self._entities_below = not self._entities_below
        elif event.key == pygame.K_f:
            self.search_mode = not self.search_mode
            self.search_text = ""
            self.search_cache_id = None
        elif event.key == pygame.K_g:
            self.highlight_all = not self.highlight_all
        elif self.search_mode:
            if event.key == pygame.K_BACKSPACE:
                self.search_text = self.search_text[:-1]
                self.search_cache_id = None
            elif event.unicode.isdigit():
                if len(self.search_text) >= 2:
                    self.search_text = ""
                self.search_text += event.unicode
                self.search_cache_id = None

    def zoom_at(self, position, factor):
        screen_height = self.screen.get_height()
        mouse_x, mouse_y = position
        world_x = self.offset_x + mouse_x / self.zoom
        world_y = self.offset_y + (screen_height - mouse_y) / self.zoom
        self.zoom = min(max(self.zoom * factor, 1 / 8), TILE_SIZE * 8)
        self.offset_x = world_x - mouse_x / self.zoom
        self.offset_y = world_y - (screen_height - mouse_y) / self.zoom

    def _update_cursor_block(self):
        if self.cursor_position is None or self.blocks is None:
            self.cursor_block = None
            return
        screen_height = self.screen.get_height()
        mouse_x, mouse_y = self.cursor_position
        x = int(self.offset_x + mouse_x / self.zoom)
        y = int(self.offset_y + (screen_height - 1 - mouse_y) / self.zoom)
        width, height = self.blocks.shape
        self.cursor_block = (x, y) if 0 <= x < width and 0 <= y < height else None

    def render(self):
        self.screen.fill(BACKGROUND)
        if self.blocks is None:
            self._draw_status("Generate a world to view terrain")
            pygame.display.flip()
            return

        screen_width, screen_height = self.screen.get_size()
        world_width, world_height = self.blocks.shape
        world_x_float = self.offset_x + np.arange(screen_width) / self.zoom
        world_y_float = (
            self.offset_y + (screen_height - 1 - np.arange(screen_height)) / self.zoom
        )
        world_x = np.floor(world_x_float).astype(np.intp)
        world_y = np.floor(world_y_float).astype(np.intp)
        visible_x = (world_x >= 0) & (world_x < world_width)
        visible_y = (world_y >= 0) & (world_y < world_height)
        np.clip(world_x, 0, world_width - 1, out=world_x)
        np.clip(world_y, 0, world_height - 1, out=world_y)
        ids = self.blocks[world_x[:, None], world_y[None, :]]

        if self._force_draw_detail or self.zoom >= DETAIL_THRESHOLD:
            frac_x = world_x_float - np.floor(world_x_float)
            frac_y = world_y_float - np.floor(world_y_float)
            tile_x = np.minimum((frac_x * TILE_SIZE).astype(np.intp), TILE_SIZE - 1)
            tile_y = (
                TILE_SIZE
                - 1
                - np.minimum((frac_y * TILE_SIZE).astype(np.intp), TILE_SIZE - 1)
            )
            block_ids = np.minimum(ids, len(self.tile_atlas) - 1)
            pixels = self.tile_atlas[block_ids, tile_x[:, None], tile_y[None, :]].copy()
        else:
            pixels = self.color_lut[np.minimum(ids, len(self.color_lut) - 1)].copy()
        pixels[ids >= 43] = FLUID_COLOR
        if self._entities_below:
            self._draw_entities(screen_width, screen_height)
        terrain_layer = pygame.Surface(
            (screen_width, screen_height), pygame.SRCALPHA, 32
        )
        pygame.surfarray.blit_array(terrain_layer, pixels)
        opaque = (ids != 0) & visible_x[:, None] & visible_y[None, :]
        alpha = pygame.surfarray.pixels_alpha(terrain_layer)
        alpha[:] = opaque.astype(np.uint8) * 255
        del alpha
        self.screen.blit(terrain_layer, (0, 0))
        if not self._entities_below:
            self._draw_entities(screen_width, screen_height)
        self._draw_debug_crosses(screen_width, screen_height)
        self._draw_search(screen_width, screen_height)
        self._draw_entity_status()
        self._draw_status(self._status_text())
        pygame.display.flip()

    def _entity_data(self, entity):
        if isinstance(entity, dict):
            asset = entity.get("assetpath", entity.get("id", entity.get("name", "")))
            transform = entity.get("transform", {})
            position = transform.get("position", entity.get("position", ()))
            rotation = transform.get("rotation", entity.get("rotation_deg", 0.0))
            flipped = transform.get("isFlipped", entity.get("is_flipped", False))
            nbt = entity.get("nbt", {})
        else:
            asset = getattr(entity, "assetpath", "")
            position = getattr(entity, "position", ())
            rotation = getattr(entity, "rotation", 0.0)
            flipped = getattr(entity, "is_flipped", False)
            nbt = getattr(entity, "nbt", {})
        if isinstance(position, dict):
            position = (position.get("x", 0), position.get("y", 0))
        if not position or len(position) < 2:
            return None
        nbt = nbt if isinstance(nbt, dict) else {}
        entity_scale = nbt.get("scale", (1.0, 1.0, 1.0))
        if isinstance(entity_scale, dict):
            entity_scale = (
                entity_scale.get("x", 1.0),
                entity_scale.get("y", 1.0),
                entity_scale.get("z", 1.0),
            )
        if len(entity_scale) < 2:
            entity_scale = (1.0, 1.0, 1.0)
        color = nbt.get("color")
        if color is not None and len(color) < 3:
            color = None
        asset_name = Path(str(asset)).stem.lower()
        return (
            asset_name,
            float(position[0]),
            float(position[1]),
            float(rotation),
            bool(flipped) or float(entity_scale[0]) < 0,
            abs(float(entity_scale[0])),
            abs(float(entity_scale[1])),
            tuple(float(channel) for channel in color[:4]) if color else None,
            nbt,
        )

    def _draw_entities(self, screen_width, screen_height):
        self.hovered_entity = None
        scale = self.zoom / TILE_SIZE
        ww, wh = self.blocks.shape
        for entity in self.entities:
            data = self._entity_data(entity)
            if data is None:
                continue
            (
                name,
                world_x,
                world_y,
                rotation,
                flipped,
                scale_x,
                scale_y,
                color,
                nbt,
            ) = data
            entity_position = (world_x, world_y)
            image = self.entity_images.get(name)
            if image is None:
                continue
            world_x += ww / 2 + 1
            world_y += wh / 2 + 1
            width = max(round(image.get_width() * scale * scale_x), 2)
            height = max(round(image.get_height() * scale * scale_y), 2)
            cache_key = (
                name,
                width,
                height,
                round(rotation, 3),
                flipped,
                color,
            )
            sprite = self.icon_cache.get(cache_key)
            if sprite is None:
                sprite = pygame.transform.scale(image, (width, height))
                if flipped:
                    sprite = pygame.transform.flip(sprite, True, False)
                if color is not None:
                    tint = tuple(
                        max(0, min(255, round(channel * 255))) for channel in color
                    )
                    if len(tint) == 3:
                        tint = (*tint, 255)
                    sprite.fill(tint, special_flags=pygame.BLEND_RGBA_MULT)
                if rotation:
                    sprite = pygame.transform.rotate(sprite, rotation)
                if len(self.icon_cache) >= ICON_CACHE_LIMIT:
                    self.icon_cache.clear()
                self.icon_cache[cache_key] = sprite
            x = round((world_x - self.offset_x) * self.zoom)
            y = round(screen_height - (world_y - self.offset_y) * self.zoom)
            if (
                -sprite.get_width() <= x <= screen_width
                and -sprite.get_height() <= y <= screen_height
            ):
                rect = sprite.get_rect(center=(x, y))
                self.screen.blit(sprite, rect)
                if self.cursor_position is not None and rect.collidepoint(
                    self.cursor_position
                ):
                    local_x = self.cursor_position[0] - rect.left
                    local_y = self.cursor_position[1] - rect.top
                    if sprite.get_at((local_x, local_y))[3] > 0:
                        self.hovered_entity = {
                            "name": name,
                            "position": entity_position,
                            "rotation": rotation,
                            "flipped": flipped,
                            "scale": (scale_x, scale_y),
                            "nbt": nbt,
                        }

    def _draw_entity_status(self):
        if self.hovered_entity is None:
            return
        entity = self.hovered_entity
        nbt_text = json.dumps(entity["nbt"], ensure_ascii=True, separators=(",", ":"))
        position = entity["position"]
        scale_x, scale_y = entity["scale"]
        text = (
            f"{entity['name']}  pos=({position[0]:.2f}, {position[1]:.2f})  "
            f"rot={entity['rotation']:.2f}  flipped={entity['flipped']}  "
            f"scale=({scale_x:.2f}, {scale_y:.2f})  NBT={nbt_text}"
        )
        max_width = max(self.screen.get_width() - 28, 1)
        lines = []
        line = ""
        for character in text:
            if line and self.font.size(line + character)[0] > max_width:
                lines.append(line)
                line = character
            else:
                line += character
        if line:
            lines.append(line)

        max_lines = min(
            6,
            max((self.screen.get_height() - 56) // self.font.get_linesize(), 1),
        )
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            last_line = lines[-1].rstrip()
            while last_line and self.font.size(last_line + "...")[0] > max_width:
                last_line = last_line[:-1]
            lines[-1] = last_line + "..."
        labels = [self.font.render(line, True, (235, 235, 240)) for line in lines]
        line_height = self.font.get_linesize()
        panel = pygame.Rect(
            8,
            self.screen.get_height() - 42 - len(labels) * line_height,
            min(
                max(label.get_width() for label in labels) + 12,
                max(self.screen.get_width() - 16, 1),
            ),
            len(labels) * line_height + 8,
        )
        pygame.draw.rect(self.screen, STATUS_BACKGROUND, panel)
        for index, label in enumerate(labels):
            self.screen.blit(
                label, (panel.left + 6, panel.top + 4 + index * line_height)
            )

    def _draw_debug_crosses(self, screen_width, screen_height):
        arm = max(4, round(self.zoom * 2))
        line_width = max(1, round(self.zoom / 3))
        for cross in self.debug_crosses:
            if isinstance(cross, dict):
                cross = cross.get("position", (cross.get("x", 0), cross.get("y", 0)))
            if len(cross) < 2:
                continue
            x = round((float(cross[0]) + 0.5 - self.offset_x) * self.zoom)
            y = round(
                screen_height - (float(cross[1]) + 0.5 - self.offset_y) * self.zoom
            )
            if -arm <= x <= screen_width + arm and -arm <= y <= screen_height + arm:
                pygame.draw.line(
                    self.screen, (255, 51, 51), (x - arm, y), (x + arm, y), line_width
                )
                pygame.draw.line(
                    self.screen, (255, 51, 51), (x, y - arm), (x, y + arm), line_width
                )

    def _search_target(self):
        if not self.search_text:
            return None
        block_id = int(self.search_text)
        if self.search_cache_id != block_id:
            self.search_cache_id = block_id
            self.search_positions = np.argwhere(self.blocks == block_id)
        if not len(self.search_positions) or self.cursor_block is None:
            return None
        distance = ((self.search_positions - np.asarray(self.cursor_block)) ** 2).sum(
            axis=1
        )
        return tuple(int(value) for value in self.search_positions[distance.argmin()])

    def _draw_search(self, screen_width, screen_height):
        if not self.search_mode or not self.search_text:
            return
        if self.highlight_all:
            radius = max(2, round(self.zoom / 2))
            for block_x, block_y in self.search_positions:
                x = round((int(block_x) + 0.5 - self.offset_x) * self.zoom)
                y = round(
                    screen_height - (int(block_y) + 0.5 - self.offset_y) * self.zoom
                )
                if (
                    -radius <= x <= screen_width + radius
                    and -radius <= y <= screen_height + radius
                ):
                    pygame.draw.circle(self.screen, (153, 153, 51), (x, y), radius, 1)
        target = self._search_target()
        if target is not None and self.cursor_position is not None:
            x = round((target[0] + 0.5 - self.offset_x) * self.zoom)
            y = round(screen_height - (target[1] + 0.5 - self.offset_y) * self.zoom)
            pygame.draw.line(
                self.screen, (255, 255, 51), self.cursor_position, (x, y), 2
            )
            pygame.draw.circle(
                self.screen, (255, 255, 51), (x, y), max(4, round(self.zoom / 2)), 2
            )

    def _status_text(self):
        mode = (
            "detail (forced)"
            if self._force_draw_detail
            else (
                "detail"
                if self._force_draw_detail or self.zoom >= DETAIL_THRESHOLD
                else "overview"
            )
        )
        if self.cursor_block is None:
            text = f"zoom={self.zoom:.2f}px/block  mode={mode}  R fit  drag pan  wheel zoom"
        else:
            x, y = self.cursor_block
            block_id = int(self.blocks[x, y])
            tile_name = self.blockinfo.get(block_id, f"unknown({block_id})")
            if block_id >= 43:
                tile_name = f"liquid {block_id}"
            text = f"zoom={self.zoom:.2f}px/block  pos=({x},{y})  tile={tile_name} ({block_id})  mode={mode}"
        if self.search_mode:
            text += f"  |  F search id: {self.search_text or '__'}  G highlight"
            if self.search_text:
                target = self._search_target()
                if not len(self.search_positions):
                    text += "  not found"
                elif target is None:
                    text += "  move cursor over world"
                else:
                    text += f"  nearest=({target[0]},{target[1]})"
        return text

    def _draw_status(self, text):
        label = self.font.render(text, True, (235, 235, 240))
        if label.get_width() > self.screen.get_width() - 16:
            label = pygame.transform.scale(
                label, (self.screen.get_width() - 16, label.get_height())
            )
        bounds = label.get_rect(bottomleft=(8, self.screen.get_height() - 8))
        pygame.draw.rect(self.screen, STATUS_BACKGROUND, bounds.inflate(12, 8))
        self.screen.blit(label, bounds)

    async def run(self):
        while self.running:
            for event in pygame.event.get():
                self.handle_event(event)
            self.render()
            await asyncio.sleep(1 / 60)
        pygame.quit()
